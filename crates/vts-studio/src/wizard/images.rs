//! Pictures and layers as egui textures: decoded and scaled on a job's
//! thread, uploaded on the UI thread, drawn fitted over a checkerboard.

use eframe::egui;
use image::RgbaImage;
use image::imageops::FilterType;

/// The longest side of a picture or layer as shown; larger ones are scaled
/// down (the view is never that large, and sixteen full-size layers would
/// be hundreds of MB of textures).
pub const VIEW_SIDE: u32 = 1024;

/// The longest side of a layer's thumbnail in the layer list.
pub const THUMB_SIDE: u32 = 96;

/// `image` as an egui image (premultiplied alpha) at most `max_side` px on
/// its longer side. It is premultiplied before it is scaled, so transparent
/// pixels' colour does not bleed into the edges as a dark fringe.
pub fn color_image(image: &RgbaImage, max_side: u32) -> egui::ColorImage {
    let (w, h) = image.dimensions();
    let full = egui::ColorImage::from_rgba_unmultiplied([w as usize, h as usize], image.as_raw());
    let (tw, th) = fit((w, h), max_side);
    if (tw, th) == (w, h) {
        return full;
    }
    let Some(premultiplied) = RgbaImage::from_raw(w, h, full.as_raw().to_vec()) else {
        return full;
    };
    let small = image::imageops::resize(&premultiplied, tw, th, FilterType::Triangle);
    egui::ColorImage::from_rgba_premultiplied([tw as usize, th as usize], small.as_raw())
}

/// `image` cropped to its painted pixels (alpha 8 or more) with a small
/// margin, so a thumbnail of a small part (a brow, a lash) shows the part
/// rather than an empty canvas; the image itself when nothing is painted.
pub fn crop_to_content(image: &RgbaImage) -> RgbaImage {
    const MARGIN: u32 = 4;
    let (mut x0, mut y0, mut x1, mut y1) = (u32::MAX, u32::MAX, 0, 0);
    for (x, y, pixel) in image.enumerate_pixels() {
        if pixel.0[3] >= 8 {
            (x0, y0, x1, y1) = (x0.min(x), y0.min(y), x1.max(x), y1.max(y));
        }
    }
    if x0 > x1 {
        return image.clone();
    }
    let (x0, y0) = (x0.saturating_sub(MARGIN), y0.saturating_sub(MARGIN));
    let (x1, y1) = ((x1 + MARGIN).min(image.width() - 1), (y1 + MARGIN).min(image.height() - 1));
    image::imageops::crop_imm(image, x0, y0, x1 - x0 + 1, y1 - y0 + 1).to_image()
}

/// `size` scaled down (never up) so its longer side is at most `max_side`,
/// each side at least 1.
pub fn fit((w, h): (u32, u32), max_side: u32) -> (u32, u32) {
    let longest = w.max(h);
    if longest <= max_side || longest == 0 {
        return (w, h);
    }
    let scale = |side: u32| ((u64::from(side) * u64::from(max_side) / u64::from(longest)) as u32).max(1);
    (scale(w), scale(h))
}

/// The largest rect of `size`'s aspect inside `area`, centred.
pub fn fit_rect(area: egui::Rect, size: egui::Vec2) -> egui::Rect {
    if !(size.x > 0.0 && size.y > 0.0) {
        return egui::Rect::from_center_size(area.center(), egui::Vec2::ZERO);
    }
    let scale = (area.width() / size.x).min(area.height() / size.y).max(0.0);
    egui::Rect::from_center_size(area.center(), size * scale)
}

/// A 2 × 2 checker texture, repeated behind transparent pictures.
pub fn checker_texture(ctx: &egui::Context) -> egui::TextureHandle {
    let (light, dark) = (egui::Color32::from_gray(96), egui::Color32::from_gray(72));
    let image = egui::ColorImage::new([2, 2], vec![light, dark, dark, light]);
    let options = egui::TextureOptions {
        magnification: egui::TextureFilter::Nearest,
        minification: egui::TextureFilter::Nearest,
        wrap_mode: egui::TextureWrapMode::Repeat,
        mipmap_mode: None,
    };
    ctx.load_texture("vts-studio checker", image, options)
}

/// Paints the checkerboard over `rect`, `cell` points per square.
pub fn paint_checker(painter: &egui::Painter, checker: &egui::TextureHandle, rect: egui::Rect, cell: f32) {
    let uv = egui::Rect::from_min_max(egui::Pos2::ZERO, egui::pos2(rect.width(), rect.height()) / (2.0 * cell));
    painter.image(checker.id(), rect, uv, egui::Color32::WHITE);
}

/// The full-texture UV rect.
pub const FULL_UV: egui::Rect = egui::Rect::from_min_max(egui::Pos2::ZERO, egui::pos2(1.0, 1.0));

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sizes_fit_without_growing() {
        assert_eq!(fit((1100, 1189), 1024), (947, 1024));
        assert_eq!(fit((300, 200), 1024), (300, 200));
        assert_eq!(fit((5000, 1), 100), (100, 1));
        assert_eq!(fit((0, 0), 100), (0, 0));
    }

    #[test]
    fn thumbnails_crop_to_the_painted_pixels() {
        let mut image = RgbaImage::new(100, 80);
        image.put_pixel(40, 30, image::Rgba([0, 0, 0, 255]));
        image.put_pixel(50, 31, image::Rgba([0, 0, 0, 7]));
        image.put_pixel(45, 35, image::Rgba([0, 0, 0, 8]));
        assert_eq!(crop_to_content(&image).dimensions(), (14, 14), "4 px around x 40..=45, y 30..=35");
        image.put_pixel(99, 0, image::Rgba([0, 0, 0, 255]));
        assert_eq!(crop_to_content(&image).dimensions(), (64, 40), "clamped to the canvas");
        assert_eq!(crop_to_content(&RgbaImage::new(5, 4)).dimensions(), (5, 4), "nothing painted");
    }

    #[test]
    fn rects_fit_with_the_aspect_kept() {
        let area = egui::Rect::from_min_size(egui::pos2(10.0, 20.0), egui::vec2(200.0, 100.0));
        let fitted = fit_rect(area, egui::vec2(50.0, 50.0));
        assert_eq!(fitted, egui::Rect::from_center_size(area.center(), egui::vec2(100.0, 100.0)));
        assert_eq!(fit_rect(area, egui::Vec2::ZERO).size(), egui::Vec2::ZERO);
    }

    #[test]
    fn scaling_premultiplies_first() {
        // An opaque white pixel beside a transparent black one: scaled to
        // one pixel, it is half-covered white, not a grey.
        let mut image = RgbaImage::new(2, 1);
        image.put_pixel(0, 0, image::Rgba([255, 255, 255, 255]));
        let small = color_image(&image, 1);
        assert_eq!(small.size, [1, 1]);
        let pixel = small.pixels[0];
        assert!((126..=129).contains(&pixel.a()), "{pixel:?}");
        assert_eq!(pixel.to_srgba_unmultiplied()[..3], [255, 255, 255], "{pixel:?}");
        assert_eq!(color_image(&image, 4).size, [2, 1], "not scaled up");
    }
}
