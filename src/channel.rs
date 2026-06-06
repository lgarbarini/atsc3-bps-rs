//! US (ATSC) TV RF channel ↔ center-frequency mapping and range parsing.
//!
//! Center = lowest band edge + 3 MHz. Bands:
//!   * low-VHF  ch 2–6   (54–88 MHz, with the FM gap between 4 and 5)
//!   * high-VHF ch 7–13  (174–216 MHz)
//!   * UHF      ch 14–36 (470–608 MHz, post-repack max is 36)

/// Center frequency (Hz) of US TV RF channel `ch`, or `None` if out of range.
pub fn channel_center_hz(ch: u32) -> Option<i64> {
    let mhz = match ch {
        2..=4 => 57 + (ch - 2) * 6,     // 57, 63, 69
        5..=6 => 79 + (ch - 5) * 6,     // 79, 85
        7..=13 => 177 + (ch - 7) * 6,   // 177 … 213
        14..=36 => 473 + (ch - 14) * 6, // 473 … 605
        _ => return None,
    };
    Some(mhz as i64 * 1_000_000)
}

/// Nearest TV channel to a center frequency (inverse of [`channel_center_hz`]),
/// for labeling a `--freq`. `None` if it isn't within 3 MHz of a channel center.
pub fn freq_to_channel(hz: i64) -> Option<u32> {
    (2..=36).find(|&ch| channel_center_hz(ch).is_some_and(|c| (c - hz).abs() < 3_000_000))
}

/// Parse a channel-range spec into a sorted, de-duplicated channel list.
/// Accepts comma-separated singletons and inclusive ranges, e.g.
/// `"7"`, `"7-13"`, `"7,9,11"`, `"2-6,14-20"`. Invalid channel numbers are
/// rejected with an error.
pub fn parse_channels(spec: &str) -> Result<Vec<u32>, String> {
    let mut out = Vec::new();
    for part in spec.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        match part.split_once('-') {
            Some((a, b)) => {
                let lo: u32 = a.trim().parse().map_err(|_| format!("bad channel '{a}'"))?;
                let hi: u32 = b.trim().parse().map_err(|_| format!("bad channel '{b}'"))?;
                if lo > hi {
                    return Err(format!("range {lo}-{hi} is backwards"));
                }
                out.extend(lo..=hi);
            }
            None => out.push(part.parse().map_err(|_| format!("bad channel '{part}'"))?),
        }
    }
    out.sort_unstable();
    out.dedup();
    for &ch in &out {
        if channel_center_hz(ch).is_none() {
            return Err(format!("channel {ch} is not a US TV RF channel (2-36)"));
        }
    }
    if out.is_empty() {
        return Err("no channels specified".into());
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn known_centers() {
        assert_eq!(channel_center_hz(7), Some(177_000_000)); // ch7 (the BPS station)
        assert_eq!(channel_center_hz(2), Some(57_000_000));
        assert_eq!(channel_center_hz(13), Some(213_000_000));
        assert_eq!(channel_center_hz(14), Some(473_000_000));
        assert_eq!(channel_center_hz(36), Some(605_000_000));
        assert_eq!(channel_center_hz(37), None);
        assert_eq!(channel_center_hz(1), None);
    }

    #[test]
    fn roundtrip_channel() {
        for ch in 2..=36 {
            let f = channel_center_hz(ch).unwrap();
            assert_eq!(freq_to_channel(f), Some(ch));
        }
    }

    #[test]
    fn parse_ranges() {
        assert_eq!(parse_channels("7").unwrap(), vec![7]);
        assert_eq!(parse_channels("7-9").unwrap(), vec![7, 8, 9]);
        assert_eq!(parse_channels("11,7,7-8").unwrap(), vec![7, 8, 11]);
        assert!(parse_channels("7-99").is_err());
        assert!(parse_channels("9-7").is_err());
        assert!(parse_channels("x").is_err());
    }
}
