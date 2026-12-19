//! Display math is a reversible paint choice. Never send bytes, change line
//! breaks or store a second transcript. Only typeset complete visible blocks.
use crate::vt::{self, Rgb};
use gpui::{App, Pixels, RenderImage, Size, Window, px, size};
use ratex_layout::{LayoutOptions, layout, to_display_list, validate_layout};
use ratex_render::{RenderOptions, render_to_png};
use ratex_types::{color::Color, math_style::MathStyle};
use std::cell::OnceCell;
use std::collections::VecDeque;
use std::ops::Range;
use std::rc::Rc;
use std::sync::Arc;

const MAX_ROWS: usize = 16;
const MAX_BYTES: usize = 1536;
const MAX_VISIBLE: usize = 12;
const CACHE_SIZE: usize = 20;
const RASTER_EM: f32 = 56.0;
const DISPLAY_SCALE: f32 = 1.44;

#[derive(Clone, Debug, PartialEq, Eq)]
struct Formula {
    tex: String,
    ink: Rgb,
}

#[derive(Debug)]
struct Block {
    rows: Range<usize>,
    col: usize,
    formula: Formula,
}

fn blank(c: &vt::Cell) -> bool {
    c.text.is_empty() || c.text == " "
}

// A line includes the original cell offsets. Empty cells in the middle
// stand for spaces, except for the second cell of a wide character.
fn line(row: &[vt::Cell]) -> Option<String> {
    let start = row.iter().position(|c| !blank(c))?;
    let end = row.iter().rposition(|c| !blank(c))?;
    let mut text = String::new();
    for (x, c) in row.iter().enumerate().take(end + 1).skip(start) {
        if c.text.is_empty() {
            if !row[x - 1].wide {
                text.push(' ');
            }
        } else {
            text.push_str(&c.text);
        }
        if text.len() > MAX_BYTES {
            return None;
        }
    }
    Some(text)
}

fn scan(frame: &vt::Frame, wraps: impl Fn(usize) -> bool) -> Vec<Block> {
    let mut found = Vec::new();
    let mut fence = None;
    let mut y = 0;
    while y < frame.rows.len() && found.len() < MAX_VISIBLE {
        let start = y;
        let row = &frame.rows[y];
        y += 1;
        let Some(col) = row.iter().position(|c| !blank(c)) else { continue };
        let first = &row[col];
        match first.text.as_str() {
            "`" | "~" => {
                if row[col..].get(..3).is_some_and(|s| s.iter().all(|c| c.text == first.text)) {
                    if fence == Some(first.text.as_str()) {
                        fence = None;
                    } else if fence.is_none() {
                        fence = Some(first.text.as_str());
                    }
                }
                continue;
            }
            "\\" | "$" if fence.is_none() => {}
            _ => continue,
        }
        let Some(open) = line(row) else { continue };
        let (left, right) = if open.starts_with(r"\[") {
            (r"\[", r"\]")
        } else if open.starts_with(r"\(") {
            (r"\(", r"\)")
        } else if open.starts_with("$$") {
            ("$$", "$$")
        } else {
            continue;
        };
        let body = &open[left.len()..];
        let tex = if let Some(tex) = body.strip_suffix(right) {
            tex.trim().to_owned()
        } else if body.is_empty() {
            let mut tex = String::new();
            let mut end = y;
            let limit = frame.rows.len().min(start + MAX_ROWS);
            while end < limit {
                let Some(part) = line(&frame.rows[end]) else { break };
                if part == right {
                    y = end + 1;
                    break;
                }
                if part.contains(left) || part.contains(right) || tex.len() + 1 + part.len() > MAX_BYTES {
                    break;
                }
                if !tex.is_empty() && !wraps(end - 1) {
                    tex.push('\n');
                }
                tex.push_str(&part);
                end += 1;
            }
            if y == start + 1 {
                continue;
            }
            tex
        } else {
            continue;
        };
        let rows = start..y;
        if tex.is_empty()
            || frame.cursor_cell.is_some_and(|(_, cy)| rows.contains(&(cy as usize)))
            || frame.search_spans.iter().any(|s| rows.contains(&(s.row as usize)))
            || frame.rows[rows.clone()].iter().any(|row| {
                row.iter().any(|c| {
                    c.selection_bg.is_some()
                        || c.bg.is_some_and(|bg| bg != frame.bg)
                        || c.strike
                        || c.underline.is_some()
                })
            })
        {
            continue;
        }
        found.push(Block { rows, col, formula: Formula { tex, ink: first.fg } });
    }
    found
}

struct Raster {
    image: Arc<RenderImage>,
    width_em: f32,
    height_em: f32,
}

pub(super) struct Equation {
    pub rows: Range<usize>,
    pub col: usize,
    pub top: Pixels,
    pub size: Size<Pixels>,
    pub image: Arc<RenderImage>,
}

type Pending = Rc<OnceCell<Option<Raster>>>;

#[derive(Default)]
pub(super) struct Math {
    pub enabled: bool,
    // Scope cached content to this terminal. Cache failures too, so a
    // spinner redrawing the screen won't keep retrying unsupported TeX.
    cache: VecDeque<(Formula, u16, Pending)>,
}

impl Math {
    fn lookup(&mut self, formula: Formula, device_em: u16, window: &mut Window, cx: &App) -> Option<&Raster> {
        if let Some(i) = self.cache.iter().position(|(f, em, _)| *f == formula && *em == device_em) {
            let entry = self.cache.remove(i)?;
            self.cache.push_front(entry);
            return self.cache.front()?.2.get()?.as_ref();
        }
        // Never build a backlog while rapidly scrolling through output.
        if self.cache.iter().filter(|(_, _, slot)| slot.get().is_none()).count() >= 2 {
            return None;
        }
        if self.cache.len() == CACHE_SIZE {
            let i = self.cache.iter().rposition(|(_, _, slot)| slot.get().is_some())?;
            // GPUI retains any tiles still used by the previous frame.
            self.cache.remove(i);
        }
        let slot = Rc::new(OnceCell::new());
        self.cache.push_front((formula.clone(), device_em, slot.clone()));
        let weak = Rc::downgrade(&slot);
        window
            .spawn(cx, async move |cx| {
                let raster = cx
                    .background_executor()
                    .spawn(async move { std::panic::catch_unwind(|| render(&formula, device_em)).ok().flatten() })
                    .await;
                if let Some(slot) = weak.upgrade() {
                    let _ = slot.set(raster);
                    // Positions are always resolved again against the new frame.
                    let _ = cx.update(|window, _| window.refresh());
                }
            })
            .detach();
        None
    }

    pub(super) fn visible(
        &mut self,
        frame: &vt::Frame,
        vt: &vt::Vt,
        cell: Size<Pixels>,
        window: &mut Window,
        cx: &App,
    ) -> Vec<Equation> {
        let font = crate::settings::font_size();
        let target = (font * DISPLAY_SCALE * window.scale_factor()).round();
        let device_em = target.clamp(10., RASTER_EM) as u16;
        let mut equations = Vec::new();
        for Block { rows, col, formula } in scan(frame, |y| vt.viewport_wraps(y)) {
            let width = f32::from(cell.width) * frame.rows[rows.start].len().saturating_sub(col) as f32;
            let height = f32::from(cell.height) * rows.len() as f32;
            let Some(raster) = self.lookup(formula, device_em, window, cx) else { continue };
            let Some((w, h)) = raster.fit(width, height, target / window.scale_factor()) else { continue };
            equations.push(Equation {
                rows,
                col,
                size: size(px(w), px(h)),
                top: px((height - h) * 0.5),
                image: raster.image.clone(),
            });
        }
        equations
    }
}

impl Raster {
    fn fit(&self, width: f32, height: f32, target_em: f32) -> Option<(f32, f32)> {
        let em = target_em.min(width / self.width_em).min(height / self.height_em);
        (em >= target_em * 0.58).then_some((self.width_em * em, self.height_em * em))
    }
}

// Treat agent output as untrusted. Only plain math and built-in operators
// enter the renderer. No user macros, links, files, colors or hidden text.
#[rustfmt::skip]
fn math_only(s: &str) -> bool {
    if s.is_empty() || s.len() > MAX_BYTES {
        return false;
    }
    let mut rest = s.chars().peekable();
    let mut commands = 0;
    while let Some(ch) = rest.next() {
        match ch {
            '\\' => {
                commands += 1;
                if commands > 96 { return false; }
                let name: String = std::iter::from_fn(|| rest.next_if(char::is_ascii_alphabetic)).collect();
                if name.is_empty() {
                    if !matches!(rest.next(), Some('{' | '}' | '|' | ' ' | ',' | ';' | ':' | '!' | '%' | '_' | '#' | '\\')) {
                        return false;
                    }
                } else if !matches!(name.as_str(),
                    "frac" | "tfrac" | "dfrac" | "sqrt" | "binom" | "dbinom" | "tbinom"
                    | "left" | "right" | "middle" | "big" | "Big" | "bigg" | "Bigg"
                    | "bigl" | "bigr" | "Bigl" | "Bigr" | "biggl" | "biggr" | "Biggl" | "Biggr"
                    | "alpha" | "beta" | "gamma" | "delta" | "epsilon" | "varepsilon" | "zeta" | "eta"
                    | "theta" | "vartheta" | "iota" | "kappa" | "varkappa" | "lambda" | "mu" | "nu"
                    | "xi" | "pi" | "varpi" | "rho" | "varrho" | "sigma" | "varsigma" | "tau"
                    | "upsilon" | "phi" | "varphi" | "chi" | "psi" | "omega" | "Gamma" | "Delta"
                    | "Theta" | "Lambda" | "Xi" | "Pi" | "Sigma" | "Upsilon" | "Phi" | "Psi" | "Omega"
                    | "mathbf" | "mathbb" | "mathcal" | "mathit" | "mathfrak" | "mathscr" | "mathsf"
                    | "mathtt" | "mathrm" | "rm" | "bf" | "it" | "cal" | "text" | "textrm" | "textbf"
                    | "textit" | "bm" | "boldsymbol" | "displaystyle" | "textstyle" | "operatorname"
                    | "overline" | "underline" | "underbrace" | "overbrace" | "overset" | "underset"
                    | "vec" | "hat" | "widehat" | "tilde" | "widetilde" | "bar" | "dot" | "ddot"
                    | "acute" | "check" | "breve" | "grave" | "overrightarrow" | "boxed"
                    | "sum" | "prod" | "coprod" | "int" | "iint" | "iiint" | "oint" | "lim" | "sup" | "inf"
                    | "min" | "max" | "limsup" | "liminf" | "limits" | "nolimits" | "det" | "arg" | "dim"
                    | "exp" | "log" | "ln" | "cos" | "sin" | "tan" | "cot" | "sec" | "csc" | "arccos"
                    | "arcsin" | "arctan" | "cosh" | "sinh" | "tanh" | "Re" | "Im" | "pmod" | "mod" | "bmod"
                    | "nabla" | "partial" | "infty" | "ell" | "hbar" | "hslash" | "forall" | "exists"
                    | "times" | "div" | "cdot" | "cdots" | "dots" | "ldots" | "vdots" | "ddots" | "circ"
                    | "prime" | "pm" | "mp" | "approx" | "simeq" | "sim" | "cong" | "equiv" | "propto"
                    | "neq" | "ne" | "lt" | "gt" | "le" | "leq" | "ge" | "geq" | "ll" | "gg" | "in" | "notin"
                    | "subset" | "subseteq" | "supset" | "supseteq" | "cap" | "cup" | "emptyset"
                    | "bigcup" | "bigcap" | "land" | "lor" | "neg" | "setminus" | "wedge" | "vee"
                    | "langle" | "rangle" | "vert" | "Vert" | "lvert" | "rvert" | "lVert" | "rVert"
                    | "lfloor" | "rfloor" | "lceil" | "rceil" | "lbrace" | "rbrace" | "mid" | "parallel" | "perp"
                    | "rightarrow" | "leftarrow" | "leftrightarrow" | "Rightarrow" | "Leftarrow"
                    | "longrightarrow" | "longleftarrow" | "longleftrightarrow" | "longmapsto"
                    | "Longrightarrow" | "Longleftarrow" | "Longleftrightarrow" | "uparrow" | "downarrow"
                    | "xleftarrow" | "xrightarrow" | "xLeftarrow" | "xRightarrow" | "xleftrightarrow" | "xLeftrightarrow"
                    | "xhookleftarrow" | "xhookrightarrow" | "xmapsto" | "xlongequal"
                    | "xrightharpoondown" | "xrightharpoonup" | "xleftharpoondown" | "xleftharpoonup"
                    | "xrightleftharpoons" | "xleftrightharpoons" | "xtwoheadrightarrow" | "xtwoheadleftarrow"
                    | "xtofrom" | "xrightleftarrows" | "xrightequilibrium" | "xleftequilibrium"
                    | "Leftrightarrow" | "to" | "mapsto" | "iff" | "implies" | "oplus" | "otimes" | "odot"
                    | "ast" | "dagger" | "star" | "bullet" | "angle" | "degree" | "quad" | "qquad" | "enspace"
                    | "begin" | "end"
                ) {
                    return false;
                }
            }
            '$' | '%' | '#' | '`' => return false,
            c if c.is_control() && c != '\n' => return false,
            '\u{200b}'..='\u{200f}' | '\u{202a}'..='\u{202e}' | '\u{2060}'..='\u{206f}' => return false,
            _ => {}
        }
    }
    true
}

// RaTeX can silently omit a Chinese annotation on hosts without CJK fonts.
// Keep the entire original equation in that case, including its labels.
fn has_annotations(tex: &str) -> bool {
    let mut cjk =
        tex.chars().filter(|c| matches!(*c as u32, 0x3000..=0x9fff | 0xf900..=0xffef | 0x20000..=0x323af)).peekable();
    if cjk.peek().is_none() {
        return true;
    }
    let face = ratex_unicode_font::unicode_font_data_ref().and_then(|data| {
        ttf_parser::Face::parse(data.as_slice(), ratex_unicode_font::unicode_font_face_index().unwrap_or(0)).ok()
    });
    face.is_some_and(|font| cjk.all(|ch| font.glyph_index(ch).is_some()))
}

fn render(formula: &Formula, device_em: u16) -> Option<Raster> {
    if !math_only(&formula.tex) || !has_annotations(&formula.tex) {
        return None;
    }
    let nodes = ratex_parser::parse(&formula.tex).ok()?;
    let Rgb(r, g, b) = formula.ink;
    let options = LayoutOptions::default().with_style(MathStyle::Display);
    let result = layout(&nodes, &options);
    validate_layout(&result).ok()?;
    let list = to_display_list(&result);
    let (w, h) = (list.width, list.height + list.depth);
    if !(0.0..=72.).contains(&w) || !(0.0..=12.).contains(&h) || w * h > 200. {
        return None;
    }
    let opts = RenderOptions {
        font_size: RASTER_EM,
        padding: 3.,
        background_color: Color::new(0., 0., 0., 0.),
        ..Default::default()
    };
    let png = render_to_png(&list, &opts).ok()?;
    let rgba = image::load_from_memory_with_format(&png, image::ImageFormat::Png).ok()?.into_rgba8();
    // Filter coverage at the actual display scale. Point sampling thin rules
    // loses fraction bars, and averaging transparent black dims light ink.
    let mask = image::GrayImage::from_fn(rgba.width(), rgba.height(), |x, y| image::Luma([rgba[(x, y)][3]]));
    let scale = |v: u32| (v as f32 * device_em as f32 / RASTER_EM).round().max(1.) as u32;
    let alpha = image::imageops::resize(
        &mask,
        scale(mask.width()),
        scale(mask.height()),
        image::imageops::FilterType::Lanczos3,
    );
    if !alpha.as_raw().iter().any(|a| *a > 0) {
        return None;
    }
    let buf = image::RgbaImage::from_fn(alpha.width(), alpha.height(), |x, y| image::Rgba([b, g, r, alpha[(x, y)][0]]));
    Some(Raster {
        width_em: buf.width() as f32 / device_em as f32,
        height_em: buf.height() as f32 / device_em as f32,
        image: Arc::new(RenderImage::new(smallvec::smallvec![image::Frame::new(buf)])),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn blocks(f: &vt::Frame) -> Vec<Block> {
        scan(f, |_| false)
    }

    fn frame(s: &str) -> vt::Frame {
        let rows = s
            .lines()
            .map(|l| {
                let mut row = l
                    .chars()
                    .map(|c| vt::Cell { text: c.to_string(), fg: Rgb(25, 40, 85), ..Default::default() })
                    .collect::<Vec<_>>();
                row.resize(120, vt::Cell::default());
                Rc::new(row)
            })
            .collect();
        vt::Frame {
            rows,
            all: true,
            cursor: None,
            cursor_cell: None,
            bg: Rgb(248, 248, 248),
            alt_screen: true,
            search_spans: Vec::new(),
        }
    }

    const SAMPLE: &str = r"  First expression
  \[
  H_{j+1}=
  \mathcal F_{\rm out}(\Delta t)
  \left[e^{ia_0(b-1)\Delta t}H_j\right]
  \]
  With a label
  \[
  Q_{\rm sum}=
  \sqrt{a_0^2+\nabla_r^2}+a_0(b-1)
  \]
  With a radical
  \[
  Q_{\rm total}=
  \sqrt{a_0^2b^2(x,y)+\nabla_r^2}
  \]
  End";

    #[test]
    fn inline_math_keeps_the_equations_between_their_paragraphs() {
        let f = frame(SAMPLE);
        let found = blocks(&f);
        assert_eq!(found.iter().map(|b| b.rows.clone()).collect::<Vec<_>>(), vec![1..6, 7..11, 12..16]);
        for b in found {
            assert_eq!(b.col, 2);
            let image = render(&b.formula, 22).unwrap();
            let pixels = image.image.as_bytes(0).unwrap();
            assert!(pixels.chunks_exact(4).any(|p| p[3] > 200 && p[..3] == [85, 40, 25]));
            assert!(pixels.chunks_exact(4).any(|p| p[3] == 0));
            let (w, h) = image.fit(800., b.rows.len() as f32 * 18., 22.).unwrap();
            assert!((200.0..350.).contains(&w) && (28.0..50.).contains(&h));
            assert!(image.fit(60., 40., 22.).is_none());
        }
        assert_eq!(line(&f.rows[8]).as_deref(), Some(r"Q_{\rm sum}="));
    }

    #[test]
    fn inline_math_renders_a_chain_of_labeled_arrows() {
        let f = frame(
            r"  Before
  \[
  \epsilon(x,y,z)
  \xrightarrow{\text{encode input}}
  M_\ell
  \xrightarrow{\text{apply the next operation}}
  E_{\ell+1}
  \xrightarrow{\text{output}}
  J
  \]
  After",
        );
        let found = blocks(&f);
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].rows, 1..10);
        let raster = render(&found[0].formula, 23).unwrap();
        let (w, h) = raster.fit(1100., 180., 23.).unwrap();
        assert!(w > 400. && h > 25.);
        assert_eq!(line(&f.rows[3]).as_deref(), Some(r"\xrightarrow{\text{encode input}}"));
        for name in [
            "xleftarrow", "xrightarrow", "xLeftarrow", "xRightarrow", "xleftrightarrow", "xLeftrightarrow",
            "xhookleftarrow", "xhookrightarrow", "xmapsto", "xlongequal", "xrightharpoondown", "xrightharpoonup",
            "xleftharpoondown", "xleftharpoonup", "xrightleftharpoons", "xleftrightharpoons", "xtwoheadrightarrow",
            "xtwoheadleftarrow", "xtofrom", "xrightleftarrows", "xrightequilibrium", "xleftequilibrium",
        ] {
            let formula = Formula { tex: format!(r"A \{name}[n]{{k}} B"), ink: Rgb(0, 0, 0) };
            assert!(render(&formula, 23).is_some(), "{name}");
        }
    }

    #[test]
    fn inline_math_restores_a_command_broken_by_a_soft_wrap() {
        let f = frame("\\[\n\\sq\nrt{x}\n\\]");
        let found = scan(&f, |y| y == 1);
        assert_eq!(found[0].formula.tex, r"\sqrt{x}");
        assert!(render(&found[0].formula, 22).is_some());
        assert!(render(&blocks(&f)[0].formula, 22).is_none());
    }

    #[test]
    fn inline_math_reveals_only_interacting_rows() {
        let mut f = frame(SAMPLE);
        f.cursor_cell = Some((1, 3));
        assert_eq!(blocks(&f).len(), 2);
        f.search_spans.push(vt::SearchSpan { row: 9, start: 0, end: 5, selected: false });
        assert_eq!(blocks(&f)[0].rows, 12..16);
        Rc::make_mut(&mut f.rows[15])[2].selection_bg = Some(Rgb(80, 90, 60));
        assert!(blocks(&f).is_empty());
        f.cursor_cell = None;
        Rc::make_mut(&mut f.rows[2])[1].bg = Some(Rgb(50, 60, 70));
        assert!(blocks(&f).is_empty());
    }

    #[test]
    fn inline_math_leaves_clipped_code_and_surrounding_text_visible() {
        for sample in [
            "\\[\nx^2",
            "x^2\n\\]",
            "note \\[x\\]",
            "$$x$$ trailing text",
            "› $$x$$",
            "~~~tex\n$$x$$\n~~~",
            "```latex\n\\[\nx\n\\]\n```",
            "$$\nx\n\nz\n$$",
            "\\[\nx\n\\]  plus prose",
            "$$\n$$",
        ] {
            assert!(blocks(&frame(sample)).is_empty(), "{sample}");
        }
        let mut f = frame("  $$\n  x+y\n  $$\n  \\[u_n\\]\n$$v$$");
        assert_eq!(blocks(&f).len(), 3);
        f.rows.remove(0);
        assert_eq!(blocks(&f).len(), 2);
        f.rows.pop();
        assert_eq!(blocks(&f)[0].formula.tex, "u_n");
        assert_eq!(blocks(&frame(&"$$x$$\n".repeat(20))).len(), MAX_VISIBLE);
    }

    #[test]
    fn inline_math_rejects_unsafe_or_unrenderable_input() {
        for s in [
            r"\input{secret}",
            r"\href{url}{link}",
            r"A\xrightarrow{\href{url}{link}}B",
            r"\xrightarrow[\input{secret}]{k}",
            r"\xunknown{test}",
            r"\def\a{\a}\a",
            r"\phantom{hidden}",
            r"\includegraphics{file}",
            r"\color{white}text",
            r"1%more",
            r"\notARealCommand",
            r"\frac{a}{",
            "a\u{202e}b",
            &"x".repeat(MAX_BYTES + 1),
            &r"\sum".repeat(100),
        ] {
            assert!(render(&Formula { tex: s.into(), ink: Rgb(0, 0, 0) }, 20).is_none(), "{s}");
        }
    }

    #[test]
    fn inline_math_renders_dark_ink_and_retina_sizes_from_the_same_source() {
        let mut f = blocks(&frame(r"$$\frac{U}{G}$$")).remove(0).formula;
        let a = render(&f, 22).unwrap();
        f.ink = Rgb(245, 250, 255);
        let b = render(&f, 44).unwrap();
        assert!((a.width_em - b.width_em).abs() < 0.05);
        assert!((a.height_em - b.height_em).abs() < 0.05);
        assert!(b.image.as_bytes(0).unwrap().chunks_exact(4).any(|p| p[3] > 200 && p[..3] == [255, 250, 245]));
    }
}
