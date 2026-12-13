use std::borrow::Cow;
use std::io::{self, Cursor};

use base64::{Engine as _, engine::general_purpose::STANDARD};
use image::{
    AnimationDecoder, DynamicImage, GenericImageView, ImageDecoder, ImageFormat, ImageReader,
    Limits,
    codecs::{png::PngDecoder, webp::WebPDecoder},
    imageops::FilterType,
    metadata::Orientation,
};

use super::invalid;

#[derive(Clone, Copy, Debug, Default)]
pub enum ImageDetail {
    #[default]
    High,
    Original,
}

impl ImageDetail {
    fn dimensions(self, width: u32, height: u32) -> (u32, u32) {
        let (max_edge, max_tiles) = match self {
            Self::High => (2048, 2500),
            Self::Original => (6000, 10000),
        };
        let edge_ratio = (f64::from(max_edge) / f64::from(width.max(height))).min(1.0);
        let fit = |edge: u32| (f64::from(edge) * edge_ratio).round().max(1.0) as u32;
        let (width, height) = (fit(width), fit(height));
        if width.div_ceil(32) * height.div_ceil(32) <= max_tiles {
            return (width, height);
        }
        // Fit a whole grid of tiles while preserving the picture's aspect ratio.
        let (w, h) = (f64::from(width), f64::from(height));
        let columns = (f64::from(max_tiles) * w / h).sqrt().floor();
        let rows = (f64::from(max_tiles) * h / w).sqrt().floor();
        let scale = (columns * 32.0 / w).min(rows * 32.0 / h);
        ((w * scale).max(1.0) as u32, (h * scale).max(1.0) as u32)
    }
}

#[derive(Debug)]
pub struct ImagePreview {
    pub image_url: String,
    pub width: u32,
    pub height: u32,
}

const MAX_INPUT_BYTES: usize = 32 * 1024 * 1024;

/// Prepare image bytes already read by a scoped storage backend.
pub fn view_image_bytes(data: &[u8], detail: ImageDetail) -> io::Result<ImagePreview> {
    if data.len() > MAX_INPUT_BYTES {
        return Err(invalid("image exceeds the 32 MiB input limit"));
    }
    let mut reader = ImageReader::new(Cursor::new(data)).with_guessed_format()?;
    let source_format = reader
        .format()
        .ok_or_else(|| invalid("unrecognized image format"))?;
    let mut limits = Limits::default();
    limits.max_alloc = Some(128 * 1024 * 1024);
    let ((mut pixels, orientation), pass_through) = match source_format {
        ImageFormat::Png => {
            let decoder =
                PngDecoder::with_limits(Cursor::new(data), limits).map_err(image_error)?;
            if decoder.is_apng().map_err(image_error)? {
                let pixels = decode_pixels(decoder, |decoder| {
                    let frame = decoder
                        .apng()?
                        .into_frames()
                        .next()
                        .ok_or_else(|| invalid("PNG animation has no frames"))??;
                    Ok(DynamicImage::ImageRgba8(frame.into_buffer()))
                })?;
                (pixels, false)
            } else {
                (decode_pixels(decoder, DynamicImage::from_decoder)?, true)
            }
        }
        ImageFormat::WebP => {
            let mut decoder = WebPDecoder::new(Cursor::new(data)).map_err(image_error)?;
            decoder.set_limits(limits).map_err(image_error)?;
            let still = !decoder.has_animation();
            (decode_pixels(decoder, DynamicImage::from_decoder)?, still)
        }
        _ => {
            reader.limits(limits);
            let decoder = reader.into_decoder().map_err(image_error)?;
            (
                decode_pixels(decoder, DynamicImage::from_decoder)?,
                source_format == ImageFormat::Jpeg,
            )
        }
    };
    pixels.apply_orientation(orientation);
    let (width, height) = detail.dimensions(pixels.width(), pixels.height());
    let resize = (width, height) != pixels.dimensions();
    if resize {
        pixels = pixels.resize_exact(width, height, FilterType::Triangle);
    }
    let format = match source_format {
        ImageFormat::Gif => ImageFormat::Png,
        other => other,
    };
    let bytes = if pass_through && orientation == Orientation::NoTransforms && !resize {
        Cow::Borrowed(data)
    } else {
        let mut buffer = Cursor::new(Vec::new());
        pixels.write_to(&mut buffer, format).map_err(image_error)?;
        Cow::Owned(buffer.into_inner())
    };
    let image_url = format!(
        "data:{};base64,{}",
        format.to_mime_type(),
        STANDARD.encode(bytes)
    );
    Ok(ImagePreview {
        image_url,
        width,
        height,
    })
}

fn decode_pixels<D: ImageDecoder>(
    mut decoder: D,
    read: impl FnOnce(D) -> image::ImageResult<DynamicImage>,
) -> io::Result<(DynamicImage, Orientation)> {
    let (w, h) = decoder.dimensions();
    if w == 0
        || h == 0
        || u64::from(w) * u64::from(h) > 32_000_000
        || decoder.total_bytes() > 128 * 1024 * 1024
    {
        return Err(invalid(
            "image exceeds the decoded image limits or is empty",
        ));
    }
    let orientation = decoder.orientation().map_err(image_error)?;
    Ok((read(decoder).map_err(image_error)?, orientation))
}

fn image_error(error: image::ImageError) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, error)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resized_pixels_match_the_reported_dimensions() {
        for (width, height, detail, expected) in [
            (2304, 864, ImageDetail::High, (2048, 768)),
            (2048, 2048, ImageDetail::High, (1600, 1600)),
            (6401, 100, ImageDetail::Original, (6000, 94)),
        ] {
            let mut source = Cursor::new(Vec::new());
            DynamicImage::new_rgb8(width, height)
                .write_to(&mut source, ImageFormat::Png)
                .unwrap();
            let preview = view_image_bytes(source.get_ref(), detail).unwrap();
            let encoded = preview
                .image_url
                .strip_prefix("data:image/png;base64,")
                .unwrap();
            let output = STANDARD.decode(encoded).unwrap();
            let decoded = image::load_from_memory(&output).unwrap();
            assert_eq!(decoded.dimensions(), expected);
            assert_eq!((preview.width, preview.height), expected);
        }
    }

    #[test]
    fn previews_only_the_first_animation_frame() {
        // Red then blue, losslessly encoded. The APNG also has a separate yellow poster.
        let apng = concat!(
            "iVBORw0KGgoAAAANSUhEUgAAAAIAAAABCAIAAAB7QOjdAAAACGFjVEwAAAACAAAAAPONk3AAAAAP",
            "SURBVHicY/z/n4GBgQEACwMCAAzZzJoAAAAaZmNUTAAAAAAAAAACAAAAAQAAAAAAAAAAAAMACgAAg+nl",
            "GQAAABBmZEFUAAAAAXicY/zPAAIABggBAYczRZ4AAAAaZmNUTAAAAAIAAAACAAAAAQAAAAAAAAAAAAMA",
            "CgAAbn828AAAABNmZEFUAAAAA3icY2Rg+M/AwAAABAoBAa/6EywAAAAASUVORK5CYII=",
        );
        let webp = concat!(
            "UklGRoQAAABXRUJQVlA4WAoAAAACAAAAAQAAAAAAQU5JTQYAAAAAAAAAAABBTk1GKAAAAAAAAAAAAAEA",
            "AAAAACwBAAJWUDhMDwAAAC8BAAAABxD9j/4HIqL/AQBBTk1GKAAAAAAAAAAAAAEAAAAAACwBAABWUDhM",
            "DwAAAC8BAAAABxDR//4HIqL/AQA=",
        );
        for (input, format) in [(apng, ImageFormat::Png), (webp, ImageFormat::WebP)] {
            let preview =
                view_image_bytes(&STANDARD.decode(input).unwrap(), ImageDetail::High).unwrap();
            let (_, encoded) = preview.image_url.split_once(',').unwrap();
            let output = STANDARD.decode(encoded).unwrap();
            assert_eq!(image::guess_format(&output).unwrap(), format);
            let cursor = Cursor::new(&output);
            let animated = match format {
                ImageFormat::Png => PngDecoder::new(cursor).unwrap().is_apng().unwrap(),
                ImageFormat::WebP => WebPDecoder::new(cursor).unwrap().has_animation(),
                _ => unreachable!(),
            };
            assert!(!animated);
            let rgb = image::load_from_memory(&output).unwrap().into_rgb8();
            assert_eq!(rgb.dimensions(), (2, 1));
            assert!(rgb.pixels().all(|pixel| pixel.0 == [255, 0, 0]));
        }
    }

    #[test]
    fn decodes_every_format_and_preserves_still_images_that_fit() {
        for format in [
            ImageFormat::Png,
            ImageFormat::Jpeg,
            ImageFormat::WebP,
            ImageFormat::Gif,
        ] {
            let mut source = Cursor::new(Vec::new());
            DynamicImage::new_rgb8(3, 2)
                .write_to(&mut source, format)
                .unwrap();
            let bytes = source.into_inner();
            let preview = view_image_bytes(&bytes, ImageDetail::High).unwrap();
            let (_, data) = preview.image_url.split_once(',').unwrap();
            let output = STANDARD.decode(data).unwrap();
            assert_eq!(
                image::load_from_memory(&output).unwrap().dimensions(),
                (3, 2)
            );
            if format == ImageFormat::Gif {
                assert_eq!(image::guess_format(&output).unwrap(), ImageFormat::Png);
            } else {
                assert_eq!(output, bytes);
            }
        }
    }
}
