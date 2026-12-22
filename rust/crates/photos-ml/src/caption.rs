//! The text read in a photo, and the `Text in photo: ` section that `ml
//! index --ocr` keeps at the end of its caption.

use std::collections::HashSet;

use ente_ml::ocr::TextBlock;

/// Starts the section the CLI writes.
pub const SECTION_LABEL: &str = "Text in photo: ";
/// The longest caption the apps accept, in UTF-16 code units.
pub const MAX_CAPTION_UTF16: usize = 5000;
/// Blocks read with less confidence are left out.
pub const MIN_BLOCK_CONFIDENCE: f32 = 0.8;
/// Text with fewer letters or digits is not worth a caption.
pub const MIN_ALPHANUMERICS: usize = 4;

const SEPARATOR: &str = " · ";
/// Between the user's caption and the section.
const GAP: &str = "\n\n";
const ELLIPSIS: char = '…';

/// The text of `blocks` worth captioning: the confident blocks in reading
/// order (lines top to bottom, each left to right), whitespace collapsed,
/// repeats dropped, joined with ` · `. `None` when it has fewer than
/// [`MIN_ALPHANUMERICS`] letters or digits.
pub fn ocr_text(blocks: &[TextBlock]) -> Option<String> {
    struct Placed {
        text: String,
        top: f32,
        bottom: f32,
        left: f32,
    }
    let mut placed: Vec<Placed> = blocks
        .iter()
        .filter(|block| block.confidence >= MIN_BLOCK_CONFIDENCE)
        .map(|block| {
            let ys = block.points.map(|point| point.y);
            Placed {
                text: block.text.split_whitespace().collect::<Vec<_>>().join(" "),
                top: ys.into_iter().fold(f32::INFINITY, f32::min),
                bottom: ys.into_iter().fold(f32::NEG_INFINITY, f32::max),
                left: block
                    .points
                    .map(|point| point.x)
                    .into_iter()
                    .fold(f32::INFINITY, f32::min),
            }
        })
        .filter(|block| !block.text.is_empty())
        .collect();
    let middle = |block: &Placed| (block.top + block.bottom) / 2.0;
    placed.sort_by(|a, b| middle(a).total_cmp(&middle(b)));

    // A block whose middle is within a line's height joins that line.
    let mut lines: Vec<(f32, f32, Vec<Placed>)> = Vec::new();
    for block in placed {
        match lines.last_mut() {
            Some((top, bottom, line)) if middle(&block) <= *bottom => {
                *top = top.min(block.top);
                *bottom = bottom.max(block.bottom);
                line.push(block);
            }
            _ => lines.push((block.top, block.bottom, vec![block])),
        }
    }
    let mut seen = HashSet::new();
    let texts: Vec<String> = lines
        .into_iter()
        .flat_map(|(_, _, mut line)| {
            line.sort_by(|a, b| a.left.total_cmp(&b.left));
            line
        })
        .map(|block| block.text)
        .filter(|text| seen.insert(text.clone()))
        .collect();
    let text = texts.join(SEPARATOR);
    (alphanumerics(&text) >= MIN_ALPHANUMERICS).then_some(text)
}

fn alphanumerics(text: &str) -> usize {
    text.chars().filter(|c| c.is_alphanumeric()).count()
}

fn utf16_len(text: &str) -> usize {
    text.encode_utf16().count()
}

/// What to do with a photo's caption after reading its text.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Composed {
    /// The caption to save; `None` to leave it as it is.
    pub caption: Option<String>,
    /// The caption has a section with the photo's text.
    pub captioned: bool,
}

/// Puts `text` in the section at the end of the `existing` caption, after
/// the user's own caption and a blank line, replacing an earlier section.
/// The caption is kept to [`MAX_CAPTION_UTF16`] by shortening the text at a
/// word and ending it with `…`. A section the user removed (when
/// `previously_captioned`) stays removed, and a caption without room for
/// [`MIN_ALPHANUMERICS`] letters of text is left as it is.
pub fn compose(existing: Option<&str>, text: Option<&str>, previously_captioned: bool) -> Composed {
    let existing = existing.unwrap_or_default();
    let (own, section) = split(existing);
    let unchanged = Composed {
        caption: None,
        captioned: section.is_some(),
    };
    let Some(text) = text else {
        return unchanged;
    };
    if section.is_none() && previously_captioned {
        return Composed {
            caption: None,
            captioned: true,
        };
    }
    let prefix = if own.is_empty() {
        SECTION_LABEL.to_owned()
    } else {
        format!("{own}{GAP}{SECTION_LABEL}")
    };
    let Some(body) = MAX_CAPTION_UTF16
        .checked_sub(utf16_len(&prefix))
        .and_then(|room| fit(text, room))
    else {
        return unchanged;
    };
    let caption = format!("{prefix}{body}");
    Composed {
        caption: (caption != existing).then_some(caption),
        captioned: true,
    }
}

/// The user's own caption and the CLI's section after it, if there is one.
fn split(caption: &str) -> (&str, Option<&str>) {
    if let Some(section) = caption.strip_prefix(SECTION_LABEL) {
        return ("", Some(section));
    }
    match caption.rfind(&format!("{GAP}{SECTION_LABEL}")) {
        Some(start) => (
            &caption[..start],
            Some(&caption[start + GAP.len() + SECTION_LABEL.len()..]),
        ),
        None => (caption, None),
    }
}

/// `text` in at most `room` UTF-16 code units, shortened at a word with `…`
/// when it is longer; `None` when what fits is too short to keep.
fn fit(text: &str, room: usize) -> Option<String> {
    let fitted = if utf16_len(text) <= room {
        text.to_owned()
    } else {
        let limit = room.checked_sub(ELLIPSIS.len_utf16())?;
        let mut used = 0;
        let end = text
            .char_indices()
            .find(|(_, c)| {
                used += c.len_utf16();
                used > limit
            })
            .map_or(text.len(), |(index, _)| index);
        let cut = if text[end..].starts_with(char::is_whitespace) {
            &text[..end]
        } else {
            text[..end]
                .rfind(char::is_whitespace)
                .map_or(&text[..end], |space| &text[..space])
        };
        let cut = cut.trim_end_matches(|c: char| c.is_whitespace() || c == '·');
        format!("{cut}{ELLIPSIS}")
    };
    (alphanumerics(&fitted) >= MIN_ALPHANUMERICS).then_some(fitted)
}

#[cfg(test)]
mod tests {
    use ente_ml::ocr::Point;

    use super::*;

    fn block(text: &str, confidence: f32, x: f32, y: f32) -> TextBlock {
        let point = |x, y| Point { x, y };
        TextBlock {
            text: text.to_owned(),
            confidence,
            points: [
                point(x, y),
                point(x + 50.0, y),
                point(x + 50.0, y + 20.0),
                point(x, y + 20.0),
            ],
            characters: Vec::new(),
        }
    }

    #[test]
    fn blocks_are_read_line_by_line_left_to_right() {
        let blocks = [
            block("Street", 0.9, 300.0, 104.0),
            block("Exit", 0.95, 10.0, 300.0),
            block("Main", 0.9, 100.0, 100.0),
            block("Open\t  daily ", 0.85, 10.0, 200.0),
        ];
        assert_eq!(
            ocr_text(&blocks).as_deref(),
            Some("Main · Street · Open daily · Exit")
        );
    }

    #[test]
    fn unsure_empty_and_repeated_blocks_are_left_out() {
        let blocks = [
            block("SALE", 0.9, 0.0, 0.0),
            block("blurry", 0.79, 100.0, 0.0),
            block("   ", 0.99, 200.0, 0.0),
            block("SALE", 0.9, 0.0, 100.0),
            block("50% off", 0.8, 0.0, 200.0),
        ];
        assert_eq!(ocr_text(&blocks).as_deref(), Some("SALE · 50% off"));
    }

    #[test]
    fn text_needs_four_letters_or_digits() {
        assert_eq!(ocr_text(&[block("a-b-c", 0.9, 0.0, 0.0)]), None);
        assert_eq!(ocr_text(&[block("№ 12 ·", 0.9, 0.0, 0.0)]), None);
        assert_eq!(
            ocr_text(&[block("東京タワ", 0.9, 0.0, 0.0)]).as_deref(),
            Some("東京タワ")
        );
        assert_eq!(ocr_text(&[]), None);
    }

    #[test]
    fn the_section_follows_the_users_caption_after_a_blank_line() {
        let write = |existing, text| compose(existing, Some(text), false).caption.unwrap();
        assert_eq!(write(None, "EXIT"), "Text in photo: EXIT");
        assert_eq!(write(Some(""), "EXIT"), "Text in photo: EXIT");
        assert_eq!(write(Some("Trip"), "EXIT"), "Trip\n\nText in photo: EXIT");
        // A numeric caption reads as its digits.
        assert_eq!(write(Some("42"), "EXIT"), "42\n\nText in photo: EXIT");
        assert_eq!(
            write(Some("Line one\n\nline two\n"), "EXIT"),
            "Line one\n\nline two\n\n\nText in photo: EXIT"
        );
    }

    #[test]
    fn an_earlier_section_is_replaced_and_an_equal_one_is_kept() {
        let composed = compose(
            Some("Trip\n\nText in photo: OLD SIGN"),
            Some("NEW SIGN"),
            false,
        );
        assert_eq!(
            composed.caption.as_deref(),
            Some("Trip\n\nText in photo: NEW SIGN")
        );
        let same = compose(
            Some("Trip\n\nText in photo: NEW SIGN"),
            Some("NEW SIGN"),
            true,
        );
        assert_eq!(
            same,
            Composed {
                caption: None,
                captioned: true
            }
        );
        let alone = compose(Some("Text in photo: OLD"), Some("NEW TEXT"), false);
        assert_eq!(alone.caption.as_deref(), Some("Text in photo: NEW TEXT"));
    }

    #[test]
    fn no_text_or_a_removed_section_leaves_the_caption() {
        assert_eq!(
            compose(Some("Trip"), None, false),
            Composed {
                caption: None,
                captioned: false
            }
        );
        assert_eq!(
            compose(Some("Trip\n\nText in photo: SIGN"), None, false),
            Composed {
                caption: None,
                captioned: true
            }
        );
        assert_eq!(
            compose(Some("Trip"), Some("SIGN"), true),
            Composed {
                caption: None,
                captioned: true
            }
        );
    }

    #[test]
    fn long_text_is_cut_at_a_word_to_fit_five_thousand_units() {
        let text = "word ".repeat(2000);
        let caption = compose(Some("Trip"), Some(text.trim_end()), false)
            .caption
            .unwrap();
        assert!(utf16_len(&caption) <= MAX_CAPTION_UTF16);
        assert!(caption.len() > 4900);
        assert!(
            caption.ends_with("word…"),
            "{}",
            &caption[caption.len() - 20..]
        );

        let joined = vec!["SIGN"; 2000].join(SEPARATOR);
        let caption = compose(None, Some(&joined), false).caption.unwrap();
        assert!(utf16_len(&caption) <= MAX_CAPTION_UTF16);
        assert!(
            caption.ends_with("SIGN…"),
            "{}",
            &caption[caption.len() - 20..]
        );
    }

    #[test]
    fn characters_of_two_units_are_never_split() {
        // Each emoji is two UTF-16 units; the text has no spaces.
        let text = format!("abcd{}", "😀".repeat(3000));
        let caption = compose(None, Some(&text), false).caption.unwrap();
        let units = utf16_len(&caption);
        assert!(units <= MAX_CAPTION_UTF16, "{units}");
        assert!(units >= MAX_CAPTION_UTF16 - 1, "{units}");
        assert!(caption.ends_with("😀…"));
        assert!(String::from_utf16(&caption.encode_utf16().collect::<Vec<_>>()).is_ok());
    }

    #[test]
    fn a_full_caption_gets_no_section() {
        let full = "x".repeat(MAX_CAPTION_UTF16);
        assert_eq!(
            compose(Some(&full), Some("EXIT SIGN"), false),
            Composed {
                caption: None,
                captioned: false
            }
        );
        // Room for only a few letters is not enough either.
        let almost = "x".repeat(MAX_CAPTION_UTF16 - GAP.len() - SECTION_LABEL.len() - 3);
        assert_eq!(
            compose(Some(&almost), Some("EXIT SIGN"), false).caption,
            None
        );
        let enough = "x".repeat(MAX_CAPTION_UTF16 - GAP.len() - SECTION_LABEL.len() - 5);
        let caption = compose(Some(&enough), Some("EXIT SIGN"), false)
            .caption
            .unwrap();
        assert_eq!(utf16_len(&caption), MAX_CAPTION_UTF16);
        assert!(caption.ends_with("EXIT…"), "{caption}");
    }
}
