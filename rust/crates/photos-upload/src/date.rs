//! Dates recovered from file names, for screenshots, chat app exports and
//! camera names that carry no other date. A port of Ente's
//! `tryParseEpochMicrosecondsFromFileName`, including its quirks: dates are in
//! the local time zone, invalid times fall back to midnight, and dates before
//! 1990 or in the future are ignored.

use chrono::{DateTime, Datelike, NaiveDate, NaiveDateTime, NaiveTime, TimeDelta, TimeZone, Utc};

/// The creation time a file name implies, in epoch microseconds, reading the
/// date and time in `zone`. `now` bounds the result: dates in the future are
/// unrelated numbers, not dates.
pub fn creation_time_from_file_name<Tz: TimeZone>(
    file_name: &str,
    zone: &Tz,
    now: DateTime<Utc>,
) -> Option<i64> {
    let clock = Clock { zone, now };
    let micros = clock.parse_file_name(file_name)?.timestamp_micros();
    (micros != 0 && micros <= now.timestamp_micros()).then_some(micros)
}

struct Clock<'a, Tz: TimeZone> {
    zone: &'a Tz,
    now: DateTime<Utc>,
}

/// Date components as JavaScript numbers: `None` stands for `NaN`, and the
/// month is zero-based.
struct Parts {
    year: Option<f64>,
    month: Option<f64>,
    day: Option<f64>,
    hour: Option<f64>,
    minute: Option<f64>,
    second: Option<f64>,
}

impl<Tz: TimeZone> Clock<'_, Tz> {
    fn parse_file_name(&self, file_name: &str) -> Option<DateTime<Tz>> {
        let file_name = file_name.trim_matches(|c: char| c.is_whitespace() || c == '\u{feff}');
        let mut date = None;
        if file_name.starts_with("IMG-") || file_name.starts_with("VID-") {
            // WhatsApp: IMG-20171218-WA0028.jpg
            if let Some(fused) = file_name.split('-').nth(1).filter(|s| !s.is_empty()) {
                date = self.fused(fused);
            }
        } else if let Some(rest) = file_name.strip_prefix("Screenshot_") {
            // Android: Screenshot_20181227-152914.jpg
            date = self.fused(rest);
        } else if file_name.starts_with("signal-") {
            // Signal Android and Desktop use different timestamp layouts.
            let p: Vec<&str> = file_name.split('-').collect();
            let at = |i: usize| p.get(i).copied();
            if p.len() > 5 {
                let fused = format!(
                    "{}{}{}-{}{}{}",
                    p[1],
                    p[2],
                    p[3],
                    p[4],
                    p[5],
                    // JavaScript formats a missing part as "undefined".
                    at(6).unwrap_or("undefined"),
                );
                date = self.fused(&fused);
            } else if p.len() > 1 {
                let fused = format!(
                    "{}{}{}-{}",
                    p[1],
                    at(2).unwrap_or(""),
                    at(3).unwrap_or(""),
                    at(4).unwrap_or(""),
                );
                date = self.fused(&fused);
            }
        }

        if date.is_none() {
            let (name, _) = crate::kind::name_and_extension(file_name);
            if name.ends_with("_iOS") {
                // iOS exports: 20230427_145116000_iOS.jpg
                let p: Vec<&str> = name.split('_').collect();
                if p.len() == 3 {
                    date = self.fused(&format!("{}-{}", p[0], p[1]));
                }
            }
        }

        date.or_else(|| self.digit_groups(file_name))
    }

    /// `YYYYMMDD-HHMMSS`, read by position.
    fn fused(&self, s: &str) -> Option<DateTime<Tz>> {
        let units: Vec<u16> = s.encode_utf16().collect();
        let part = |start: usize, end: usize| {
            let start = start.min(units.len());
            let end = end.min(units.len());
            number(&String::from_utf16_lossy(&units[start..end]))
        };
        self.validate(&Parts {
            year: part(0, 4),
            month: part(4, 6).map(|month| month - 1.0),
            day: part(6, 8),
            hour: part(9, 11),
            minute: part(11, 13),
            second: part(13, 15),
        })
    }

    fn digit_groups(&self, s: &str) -> Option<DateTime<Tz>> {
        self.leading_digit_groups(s)
            .or_else(|| self.date_after_numbers(s))
    }

    /// A `YYYY-MM-DD` or `YYYY.MM.DD` date after other numbers, when no date
    /// comes before it.
    fn date_after_numbers(&self, s: &str) -> Option<DateTime<Tz>> {
        let start = find_separated_date(s)?;
        if self.contains_date(&s[..start]) {
            return None;
        }
        self.leading_digit_groups(&s[start..])
    }

    fn contains_date(&self, s: &str) -> bool {
        let groups = digit_runs(s);
        groups.iter().enumerate().any(|(i, group)| {
            (group.len() == 8 && self.fused(group).is_some())
                || self
                    .validate(&Parts {
                        year: number(group),
                        month: groups.get(i + 1).and_then(|g| number(g)).map(|m| m - 1.0),
                        day: groups.get(i + 2).and_then(|g| number(g)),
                        hour: None,
                        minute: None,
                        second: None,
                    })
                    .is_some()
        })
    }

    fn leading_digit_groups(&self, s: &str) -> Option<DateTime<Tz>> {
        let groups = digit_runs(s);
        let group = |i: usize| groups.get(i).and_then(|g| number(g));
        // Also recognise fused YYYYMMDD-HHMMSS dates.
        if let [date, time, ..] = groups.as_slice()
            && date.len() == 8
            && time.len() == 6
        {
            return self.fused(&format!("{date}-{time}"));
        }
        self.validate(&Parts {
            year: group(0),
            month: group(1).map(|month| month - 1.0),
            day: group(2),
            hour: group(3),
            minute: group(4),
            second: group(5),
        })
    }

    /// The local date for `parts`, at midnight when the time is missing or
    /// invalid, or `None` when the date is invalid or out of range.
    fn validate(&self, parts: &Parts) -> Option<DateTime<Tz>> {
        let date = calendar_date(parts)?;
        let has_time = parts.hour.is_some() && parts.minute.is_some() && parts.second.is_some();
        let exact = if has_time {
            clock_time(parts).and_then(|time| self.exact(date.and_time(time)))
        } else {
            None
        };
        let date_time = match exact {
            Some(date_time) => date_time,
            None => self.shifted(date.and_time(NaiveTime::MIN))?,
        };
        let year = date_time.naive_local().year();
        let this_year = self.now.with_timezone(self.zone).naive_local().year();
        (date_time.naive_local().date() == date && (1990..=this_year + 1).contains(&year))
            .then_some(date_time)
    }

    /// A local time that exists as written (the earlier one when ambiguous).
    fn exact(&self, local: NaiveDateTime) -> Option<DateTime<Tz>> {
        self.zone.from_local_datetime(&local).earliest()
    }

    fn shifted(&self, local: NaiveDateTime) -> Option<DateTime<Tz>> {
        local_time(self.zone, local)
    }
}

/// A wall-clock time in `zone` as JavaScript's `Date` reads it: the earlier
/// time when it's ambiguous, and with the offset in force before a
/// daylight-saving gap when it falls in one.
pub(crate) fn local_time<Tz: TimeZone>(zone: &Tz, local: NaiveDateTime) -> Option<DateTime<Tz>> {
    let exact = |local: NaiveDateTime| zone.from_local_datetime(&local).earliest();
    exact(local).or_else(|| {
        let before = exact(local.checked_sub_signed(TimeDelta::days(1))?)?;
        let offset = before.naive_local() - before.naive_utc();
        let utc = local.checked_sub_signed(offset)?;
        Some(zone.from_utc_datetime(&utc))
    })
}

fn calendar_date(parts: &Parts) -> Option<NaiveDate> {
    let year = integer(parts.year?)?;
    // JavaScript reads years 0 to 99 as 1900 to 1999.
    if (0..=99).contains(&year) {
        return None;
    }
    let month = integer(parts.month?)?;
    let day = integer(parts.day?)?;
    NaiveDate::from_ymd_opt(
        i32::try_from(year).ok()?,
        u32::try_from(month + 1).ok()?,
        u32::try_from(day).ok()?,
    )
}

fn clock_time(parts: &Parts) -> Option<NaiveTime> {
    let part = |value: Option<f64>| u32::try_from(integer(value?)?).ok();
    NaiveTime::from_hms_opt(part(parts.hour)?, part(parts.minute)?, part(parts.second)?)
}

fn integer(value: f64) -> Option<i64> {
    let limit = 1e15;
    (value.fract() == 0.0 && value.abs() < limit).then_some(value as i64)
}

/// JavaScript's `Number(string)` for the strings file names produce: blank is
/// zero, anything that isn't a decimal number is `NaN` (`None`).
fn number(s: &str) -> Option<f64> {
    let s = s.trim_matches(|c: char| c.is_whitespace() || c == '\u{feff}');
    if s.is_empty() {
        return Some(0.0);
    }
    if !s
        .bytes()
        .all(|b| b.is_ascii_digit() || matches!(b, b'+' | b'-' | b'.' | b'e' | b'E'))
    {
        return None;
    }
    s.parse().ok().filter(|value: &f64| value.is_finite())
}

/// Runs of ASCII digits, like JavaScript's `s.match(/\d+/g)`.
fn digit_runs(s: &str) -> Vec<&str> {
    s.split(|c: char| !c.is_ascii_digit())
        .filter(|run| !run.is_empty())
        .collect()
}

/// The byte offset of the first `\d{4}([-.])\d{2}\1\d{2}` not touching other
/// digits.
fn find_separated_date(s: &str) -> Option<usize> {
    let b = s.as_bytes();
    let digits = |range: std::ops::Range<usize>| {
        b.get(range)
            .is_some_and(|run| run.iter().all(u8::is_ascii_digit))
    };
    (0..b.len()).find(|&i| {
        let separator = b.get(i + 4).copied();
        (i == 0 || !b[i - 1].is_ascii_digit())
            && digits(i..i + 4)
            && matches!(separator, Some(b'-' | b'.'))
            && digits(i + 5..i + 7)
            && b.get(i + 7).copied() == separator
            && digits(i + 8..i + 10)
            && !b.get(i + 10).is_some_and(u8::is_ascii_digit)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::FixedOffset;

    fn now() -> DateTime<Utc> {
        Utc.with_ymd_and_hms(2026, 12, 19, 12, 0, 0).unwrap()
    }

    fn utc() -> FixedOffset {
        FixedOffset::east_opt(0).unwrap()
    }

    fn format(date: Option<DateTime<FixedOffset>>) -> Option<String> {
        use chrono::Timelike;
        let local = date?.naive_local();
        Some(format!(
            "{:04}-{:02}-{:02} {:02}:{:02}:{:02}",
            local.year(),
            local.month(),
            local.day(),
            local.hour(),
            local.minute(),
            local.second()
        ))
    }

    fn from_file_name(name: &str) -> Option<String> {
        let micros = creation_time_from_file_name(name, &utc(), now())?;
        format(Some(
            DateTime::from_timestamp_micros(micros)?.fixed_offset(),
        ))
    }

    #[test]
    fn parses_digit_groups() {
        let zone = utc();
        let clock = Clock {
            zone: &zone,
            now: now(),
        };
        for (name, expected) in [
            ("Screenshot_20220807-195908_Firefox", "2022-08-07 19:59:08"),
            ("Screenshot_20220507-195908", "2022-05-07 19:59:08"),
            ("2022-02-18 16.00.12-DCMX.png", "2022-02-18 16:00:12"),
            ("20221107_231730", "2022-11-07 23:17:30"),
            ("2020-11-01 02.31.02", "2020-11-01 02:31:02"),
            ("IMG_20210921_144423", "2021-09-21 14:44:23"),
            ("2019-10-31 155703", "2019-10-31 00:00:00"),
            ("IMG_20210921_144423_783", "2021-09-21 14:44:23"),
            (
                "Screenshot_2022-06-21-16-51-29-164_newFormat.heic",
                "2022-06-21 16:51:29",
            ),
            (
                "Screenshot 20221106 211633.com.google.android.apps.nbu.paisa.user.jpg",
                "2022-11-06 21:16:33",
            ),
            ("signal-2022-12-17-15-16-04-718.jpg", "2022-12-17 15:16:04"),
        ] {
            assert_eq!(
                format(clock.digit_groups(name)).as_deref(),
                Some(expected),
                "{name}"
            );
            assert_eq!(from_file_name(name).as_deref(), Some(expected), "{name}");
        }
    }

    #[test]
    fn parses_epoch_microseconds() {
        for (name, expected) in [
            ("20170923_220934000_iOS.jpg", "2017-09-23 22:09:34"),
            ("IMG - 3613 2024-06-29.heic", "2024-06-29 00:00:00"),
            ("IMG - 3613 2024.06.29.heic", "2024-06-29 00:00:00"),
            ("IMG - 3613 2024-06-29 09:50:00.heic", "2024-06-29 09:50:00"),
            (
                "IMG - 3613 (2) 2024-06-29_09-50-00.heic",
                "2024-06-29 09:50:00",
            ),
            ("20240631 IMG 3613 2024-06-29.heic", "2024-06-29 00:00:00"),
            ("IMG-20171218-WA0028.jpg", "2017-12-18 00:00:00"),
            ("VID-20190305-WA0001.mp4", "2019-03-05 00:00:00"),
            ("Screenshot_20181227-152914.jpg", "2018-12-27 15:29:14"),
            ("signal-2021-04-12-151545.jpg", "2021-04-12 15:15:45"),
            ("  PXL_20230102_030405.jpg ", "2023-01-02 03:04:05"),
            ("IMG_20210921_254423.jpg", "2021-09-21 00:00:00"),
        ] {
            assert_eq!(from_file_name(name).as_deref(), Some(expected), "{name}");
        }
    }

    #[test]
    fn rejects_names_without_a_usable_date() {
        let zone = utc();
        let clock = Clock {
            zone: &zone,
            now: now(),
        };
        for name in [
            "Snapchat-431959199.mp4.",
            "Snapchat-400000000.mp4",
            "Snapchat-900000000.mp4",
            "Snapchat-100-10-20-19-15-12",
            "IMG - 3613.heic",
            "IMG - 3613 2024-06-31.heic",
            "IMG - 3613 12024-06-29.heic",
            "IMG - 3613 20190101 and 2024-06-30.heic",
            "IMG - 3613 2019_1_1 and 2024-06-30.heic",
            "IMG - 3613 00002019_000001_01 and 2024-06-30.heic",
            "IMG_19891231_120000.jpg",
            "IMG_0001.jpg",
            "",
        ] {
            assert_eq!(format(clock.digit_groups(name)), None, "{name}");
            assert_eq!(from_file_name(name), None, "{name}");
        }
    }

    #[test]
    fn parses_the_same_after_a_sequence_number() {
        for name in [
            "2024-06-29 09:50:00+05:30.heic",
            "2024-06-29T9:5:1.heic",
            "2024-06-29 copy 01-02-03.heic",
            "2024-06-29 and 2024-06-30.heic",
        ] {
            let micros = creation_time_from_file_name(name, &utc(), now());
            assert!(micros.is_some(), "{name}");
            assert_eq!(
                creation_time_from_file_name(&format!("IMG - 3613 {name}"), &utc(), now()),
                micros,
                "{name}"
            );
        }
    }

    #[test]
    fn ignores_dates_in_the_future() {
        let now = Utc.with_ymd_and_hms(2024, 6, 1, 0, 0, 0).unwrap();
        assert_eq!(
            creation_time_from_file_name("Screenshot_20241201-101010.png", &utc(), now),
            None
        );
        assert!(
            creation_time_from_file_name("Screenshot_20240501-101010.png", &utc(), now).is_some()
        );
    }

    #[test]
    fn reads_dates_in_the_given_zone() {
        let kolkata = FixedOffset::east_opt(19_800).unwrap();
        let micros =
            creation_time_from_file_name("Screenshot_20220807-195908.png", &kolkata, now());
        let expected = Utc.with_ymd_and_hms(2022, 8, 7, 14, 29, 8).unwrap();
        assert_eq!(micros, Some(expected.timestamp_micros()));
    }

    #[test]
    fn reads_javascript_numbers() {
        assert_eq!(number(""), Some(0.0));
        assert_eq!(number(" 7"), Some(7.0));
        assert_eq!(number("0012"), Some(12.0));
        assert_eq!(number("-0"), Some(-0.0));
        assert_eq!(number("1a"), None);
        assert_eq!(number("un"), None);
    }
}
