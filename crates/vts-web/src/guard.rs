//! Who may ask this server for anything.
//!
//! The server runs things on the user's machine (the layer split, the
//! voice) and shows their pictures and character cards, and any page open
//! in the same browser can send requests to `127.0.0.1`. So a request is
//! answered only when the browser says it comes from the app's own pages:
//!
//! - its `Host` is this server's own address (`127.0.0.1:<port>` or
//!   `localhost:<port>`): a name some other site points at this machine
//!   (DNS rebinding) is refused;
//! - it does not come from another site (`Sec-Fetch-Site`, which browsers
//!   set and pages cannot), except by a link followed to one of the app's
//!   pages in a tab of its own, which changes nothing and shows the other
//!   site nothing;
//! - a request that changes something (`POST`) is one the browser vouches
//!   for: it names the app's own origin in `Origin` (sent with every
//!   cross-site `POST`, and not forgeable by a page), or carries
//!   `Sec-Fetch-Site: same-origin` where the browser withheld the origin.
//!
//! Every answer also tells the browser not to let another site embed or
//! read it, and the pages load nothing from anywhere else.

use crate::http::{Method, Request, Response};

/// What the app's own pages may load: only this server's files, no inline
/// script or style, nothing framed by or submitted to another site.
const PAGE_POLICY: &str = "default-src 'self'; img-src 'self' data: blob:; media-src 'self' blob:; \
    script-src 'self'; style-src 'self'; connect-src 'self'; frame-src 'self'; frame-ancestors 'self'; \
    base-uri 'none'; form-action 'self'";

/// The player (the wasm build of vts-studio, in a frame of the app's own
/// pages): WebAssembly, and the inline start-up script and styles trunk
/// writes into its page.
const PLAYER_POLICY: &str = "default-src 'self'; img-src 'self' data: blob:; \
    script-src 'self' 'unsafe-inline' 'wasm-unsafe-eval'; style-src 'self' 'unsafe-inline'; connect-src 'self'; \
    frame-ancestors 'self'; base-uri 'none'; form-action 'none'";

#[derive(Debug, Clone)]
pub struct Guard {
    /// The `Host` values that are this server: `127.0.0.1:3939`,
    /// `localhost:3939`.
    hosts: Vec<String>,
}

impl Guard {
    pub fn new(port: u16) -> Self {
        Self { hosts: vec![format!("127.0.0.1:{port}"), format!("localhost:{port}")] }
    }

    /// Why `request` is not answered, if it is not.
    pub fn check(&self, request: &Request) -> Result<(), Response> {
        let refuse = |why: &str| Err(Response::text(403, format!("Refused: {why}.\n")));
        let host = request.header("host").unwrap_or_default().to_ascii_lowercase();
        if !self.hosts.contains(&host) {
            return refuse("this address is not the app's own (open it as http://127.0.0.1 with its port)");
        }
        if let Some(site) = request.header("sec-fetch-site")
            && !matches!(site, "same-origin" | "none")
        {
            // A link to the app (in a chat, a note, a README) opens its
            // page; an image, frame, script or fetch from that site is
            // refused.
            let link = request.method != Method::Post
                && request.header("sec-fetch-mode") == Some("navigate")
                && request.header("sec-fetch-dest") == Some("document");
            if !link {
                return refuse("the request comes from another site");
            }
        }
        if request.method == Method::Post {
            let origin = request.header("origin").unwrap_or_default().to_ascii_lowercase();
            let own = origin.strip_prefix("http://").is_some_and(|host| self.hosts.iter().any(|h| h == host));
            // A browser may withhold the origin of a form it submits
            // (`Origin: null` under some referrer policies); it still says
            // where the form was.
            let withheld = matches!(origin.as_str(), "" | "null");
            let vouched = withheld && request.header("sec-fetch-site") == Some("same-origin");
            if !own && !vouched {
                return refuse("a change must come from the app's own pages");
            }
        }
        Ok(())
    }

    /// Adds the headers every answer carries; `player`: the answer is one
    /// of the player's files.
    pub fn seal(response: Response, player: bool) -> Response {
        let policy = if player { PLAYER_POLICY } else { PAGE_POLICY };
        let cached = response.get_header("cache-control").is_some();
        let response = response
            .header("content-security-policy", policy)
            .header("x-content-type-options", "nosniff")
            .header("cross-origin-resource-policy", "same-origin")
            .header("x-frame-options", "SAMEORIGIN")
            // Not `no-referrer`: under it a browser sends `Origin: null`
            // with the app's own forms.
            .header("referrer-policy", "same-origin");
        // Pages and files change under the user's hands: always asked for
        // again, unless the answer says otherwise.
        if cached { response } else { response.header("cache-control", "no-store") }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn get(host: &str) -> Request {
        Request::new(Method::Get, "/").with_header("Host", host)
    }

    fn post(host: &str, origin: Option<&str>) -> Request {
        let request = Request::new(Method::Post, "/c/x/rig/run").with_header("Host", host);
        match origin {
            Some(origin) => request.with_header("Origin", origin),
            None => request,
        }
    }

    #[test]
    fn only_the_apps_own_address_is_answered() {
        let guard = Guard::new(3939);
        assert!(guard.check(&get("127.0.0.1:3939")).is_ok());
        assert!(guard.check(&get("LocalHost:3939")).is_ok());
        // A name another site points at this machine, another port, no host.
        for host in ["evil.example:3939", "127.0.0.1:8000", "127.0.0.1", "127.0.0.1:3939.evil.example", ""] {
            assert_eq!(guard.check(&get(host)).unwrap_err().status, 403, "{host}");
        }
        assert_eq!(guard.check(&Request::new(Method::Get, "/")).unwrap_err().status, 403, "no Host at all");
    }

    #[test]
    fn another_site_cannot_read_or_change_anything() {
        let guard = Guard::new(3939);
        let own = "127.0.0.1:3939";
        // An image or frame on another site pointing here.
        let embedded = get(own).with_header("Sec-Fetch-Site", "cross-site");
        assert_eq!(guard.check(&embedded).unwrap_err().status, 403);
        assert_eq!(guard.check(&get(own).with_header("Sec-Fetch-Site", "same-site")).unwrap_err().status, 403);
        // A link on another site, followed in a tab of its own, opens the
        // page; framed there it does not, and it never changes anything.
        let link = |dest: &str| {
            get(own)
                .with_header("Sec-Fetch-Site", "cross-site")
                .with_header("Sec-Fetch-Mode", "navigate")
                .with_header("Sec-Fetch-Dest", dest)
        };
        assert!(guard.check(&link("document")).is_ok());
        assert_eq!(guard.check(&link("iframe")).unwrap_err().status, 403);
        let submitted = post(own, Some("http://127.0.0.1:3939"))
            .with_header("Sec-Fetch-Site", "cross-site")
            .with_header("Sec-Fetch-Mode", "navigate")
            .with_header("Sec-Fetch-Dest", "document");
        assert_eq!(guard.check(&submitted).unwrap_err().status, 403);
        // Typed into the address bar, and the app's own pages.
        assert!(guard.check(&get(own).with_header("Sec-Fetch-Site", "none")).is_ok());
        assert!(guard.check(&get(own).with_header("Sec-Fetch-Site", "same-origin")).is_ok());

        assert!(guard.check(&post(own, Some("http://127.0.0.1:3939"))).is_ok());
        assert!(guard.check(&post(own, Some("http://localhost:3939"))).is_ok());
        // A form on another site, a page that hides its origin, a script
        // with no browser behind it, and https (nothing serves that here).
        for origin in [
            Some("https://evil.example"),
            Some("null"),
            None,
            Some("https://127.0.0.1:3939"),
            Some("http://127.0.0.1:3939.evil.example"),
        ] {
            assert_eq!(guard.check(&post(own, origin)).unwrap_err().status, 403, "{origin:?}");
        }
        // The app's own form, its origin withheld by the browser; the same
        // from another site is still refused, and a named foreign origin
        // is never outweighed.
        let withheld = |site: &str, origin: &str| post(own, Some(origin)).with_header("Sec-Fetch-Site", site);
        assert!(guard.check(&withheld("same-origin", "null")).is_ok());
        assert!(guard.check(&post(own, None).with_header("Sec-Fetch-Site", "same-origin")).is_ok());
        assert_eq!(guard.check(&withheld("cross-site", "null")).unwrap_err().status, 403);
        assert_eq!(guard.check(&withheld("none", "null")).unwrap_err().status, 403);
        assert_eq!(guard.check(&withheld("same-origin", "https://evil.example")).unwrap_err().status, 403);
        let sealed = Guard::seal(Response::text(200, "x"), false);
        assert_eq!(sealed.get_header("referrer-policy"), Some("same-origin"));
    }

    #[test]
    fn every_answer_is_sealed() {
        let page = Guard::seal(Response::html("<p>hi</p>"), false);
        assert!(page.get_header("content-security-policy").unwrap().contains("script-src 'self';"));
        assert_eq!(page.get_header("cross-origin-resource-policy"), Some("same-origin"));
        assert_eq!(page.get_header("x-content-type-options"), Some("nosniff"));
        assert_eq!(page.get_header("cache-control"), Some("no-store"));
        let player = Guard::seal(Response::html("").header("Cache-Control", "max-age=60"), true);
        assert!(player.get_header("content-security-policy").unwrap().contains("'wasm-unsafe-eval'"));
        assert_eq!(player.get_header("cache-control"), Some("max-age=60"));
    }
}
