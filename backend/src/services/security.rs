use anyhow::{bail, Context, Result};
use reqwest::Url;
use std::net::{IpAddr, Ipv6Addr};

/// Validate user-supplied outbound override URLs (BYOK `base_url`, Qdrant override `url`)
/// to prevent SSRF against cloud metadata services, loopback, or private networks.
pub fn validate_outbound_url(raw_url: &str, allow_private: bool) -> Result<()> {
    let trimmed = raw_url.trim();
    if trimmed.is_empty() {
        bail!("URL must not be empty");
    }

    let parsed = Url::parse(trimmed)
        .with_context(|| format!("Invalid URL syntax: {}", trimmed))?;

    match parsed.scheme() {
        "http" | "https" => {}
        other => bail!("Unsupported URL scheme '{}': only http and https are allowed", other),
    }

    let host_str = parsed
        .host_str()
        .ok_or_else(|| anyhow::anyhow!("URL is missing a host"))?
        .trim_end_matches('.')
        .to_lowercase();

    if allow_private {
        return Ok(());
    }

    if host_str == "localhost"
        || host_str.ends_with(".localhost")
        || host_str.ends_with(".local")
        || host_str == "0.0.0.0"
        || host_str == "[::]"
        || host_str == "::"
    {
        bail!(
            "Blocked private/local override host '{}'. Set ALLOW_PRIVATE_OVERRIDE_URLS=true for local development.",
            host_str
        );
    }

    // Strip IPv6 brackets if present before parsing IpAddr.
    let bare_host = host_str
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .unwrap_or(&host_str);

    if let Ok(ip) = bare_host.parse::<IpAddr>() {
        if is_blocked_ip(ip) {
            bail!(
                "Blocked private/link-local/loopback IP '{}'. Set ALLOW_PRIVATE_OVERRIDE_URLS=true for local development.",
                ip
            );
        }
    }

    Ok(())
}

fn is_blocked_ip(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => {
            v4.is_loopback()
                || v4.is_private()
                || v4.is_link_local()
                || v4.is_unspecified()
                || v4.octets()[0] == 0
                || v4.is_broadcast()
                || v4.is_multicast()
        }
        IpAddr::V6(v6) => {
            if let Some(mapped) = v6.to_ipv4_mapped() {
                return is_blocked_ip(IpAddr::V4(mapped));
            }
            v6.is_loopback()
                || v6.is_unspecified()
                || v6.is_multicast()
                || is_ipv6_unique_local(v6)
                || is_ipv6_unicast_link_local(v6)
        }
    }
}

#[inline]
fn is_ipv6_unique_local(v6: Ipv6Addr) -> bool {
    (v6.segments()[0] & 0xfe00) == 0xfc00
}

#[inline]
fn is_ipv6_unicast_link_local(v6: Ipv6Addr) -> bool {
    (v6.segments()[0] & 0xffc0) == 0xfe80
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blocks_metadata_loopback_private_and_non_http() {
        assert!(validate_outbound_url("http://169.254.169.254/latest/meta-data", false).is_err());
        assert!(validate_outbound_url("http://127.0.0.1:6334", false).is_err());
        assert!(validate_outbound_url("http://10.0.0.5:8000", false).is_err());
        assert!(validate_outbound_url("http://172.16.0.1:6334", false).is_err());
        assert!(validate_outbound_url("http://192.168.1.10:11434/v1", false).is_err());
        assert!(validate_outbound_url("http://localhost:11434/v1", false).is_err());
        assert!(validate_outbound_url("http://[::1]:6334", false).is_err());
        assert!(validate_outbound_url("http://[fe80::1]:8000", false).is_err());
        assert!(validate_outbound_url("http://[fc00::1]:8000", false).is_err());
        assert!(validate_outbound_url("file:///etc/passwd", false).is_err());
    }

    #[test]
    fn allows_private_when_flag_enabled_except_non_http() {
        assert!(validate_outbound_url("http://127.0.0.1:6334", true).is_ok());
        assert!(validate_outbound_url("http://10.0.0.5:8000", true).is_ok());
        assert!(validate_outbound_url("http://localhost:11434/v1", true).is_ok());
        assert!(validate_outbound_url("file:///etc/passwd", true).is_err());
        assert!(validate_outbound_url("ftp://example.com/file", true).is_err());
    }

    #[test]
    fn allows_public_https_urls() {
        assert!(validate_outbound_url("https://api.openai.com/v1", false).is_ok());
        assert!(validate_outbound_url("https://your-cluster.cloud.qdrant.io:6334", false).is_ok());
    }
}
