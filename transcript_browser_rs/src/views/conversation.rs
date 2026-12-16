//! Central panel: iMessage-style conversation of the selected transcript.
//!
//! Layout (galleys + y offsets) is computed once per (record, width, theme)
//! and the scroll viewport only paints the visible slice.

use std::sync::Arc;

use egui::text::LayoutJob;
use egui::{
    Align2, Color32, FontId, Galley, Pos2, Rect, RichText, Sense, Stroke, TextFormat, Vec2, pos2,
    vec2,
};

use crate::app::{BrowserApp, SelectOrigin, open_in_file_manager, time_source_badge};
use crate::model::{RecordSummary, Transcript, naive_from_ts};
use crate::store::RecordId;
use crate::timefmt;

const RAIL_X: f32 = 62.0;
const BUBBLE_LEFT: f32 = 78.0;
const PAD: Vec2 = vec2(12.0, 7.0);
const META_H: f32 = 14.0;
const DIVIDER_H: f32 = 24.0;
const CLUSTER_GAP_S: f64 = 2.0;
const PAUSE_DIVIDER_S: f64 = 45.0;
const LOW_CONF: f32 = 0.55;
const TEXT_SIZE: f32 = 14.0;

pub enum ItemKind {
    Divider {
        label: String,
    },
    Bubble {
        utt: usize,
        galley: Arc<Galley>,
        meta: String,
        cluster_start: bool,
        width: f32,
    },
}

pub struct ConvItem {
    pub y: f32,
    pub h: f32,
    pub kind: ItemKind,
}

pub struct ConvLayout {
    record: RecordId,
    transcript: *const Transcript,
    width: f32,
    dark: bool,
    items: Vec<ConvItem>,
    utt_item: Vec<usize>,
    total_h: f32,
}

struct Palette {
    bubble: Color32,
    bubble_hover: Color32,
    bubble_youtube: Color32,
    bubble_youtube_hover: Color32,
    text: Color32,
    text_youtube: Color32,
    accent: Color32,
    meta: Color32,
    rail: Color32,
    chip: Color32,
    chip_text: Color32,
}

fn palette(dark: bool) -> Palette {
    if dark {
        Palette {
            bubble: Color32::from_rgb(58, 58, 60),
            bubble_hover: Color32::from_rgb(72, 72, 76),
            bubble_youtube: Color32::from_rgb(42, 42, 54),
            bubble_youtube_hover: Color32::from_rgb(54, 54, 68),
            text: Color32::from_rgb(242, 242, 247),
            text_youtube: Color32::from_rgb(168, 168, 184),
            accent: Color32::from_rgb(10, 132, 255),
            meta: Color32::from_rgb(150, 150, 158),
            rail: Color32::from_rgb(80, 80, 86),
            chip: Color32::from_rgb(44, 44, 48),
            chip_text: Color32::from_rgb(190, 190, 198),
        }
    } else {
        Palette {
            bubble: Color32::from_rgb(233, 233, 235),
            bubble_hover: Color32::from_rgb(220, 220, 224),
            bubble_youtube: Color32::from_rgb(236, 232, 240),
            bubble_youtube_hover: Color32::from_rgb(224, 220, 232),
            text: Color32::from_rgb(10, 10, 12),
            text_youtube: Color32::from_rgb(90, 90, 110),
            accent: Color32::from_rgb(0, 122, 255),
            meta: Color32::from_rgb(120, 120, 128),
            rail: Color32::from_rgb(200, 200, 206),
            chip: Color32::from_rgb(240, 240, 243),
            chip_text: Color32::from_rgb(90, 90, 98),
        }
    }
}

fn is_youtube_speaker(speaker: Option<&str>) -> bool {
    speaker.is_some_and(|s| s.eq_ignore_ascii_case("youtube"))
}

fn build_layout(
    painter: &egui::Painter,
    id: RecordId,
    rec: &RecordSummary,
    t: &Arc<Transcript>,
    width: f32,
    dark: bool,
) -> ConvLayout {
    let pal = palette(dark);
    let max_text_w = (width - BUBBLE_LEFT - 28.0 - PAD.x * 2.0).clamp(120.0, 640.0);
    let font = FontId::proportional(TEXT_SIZE);
    let meta_font = FontId::proportional(10.5);
    let mut items = Vec::with_capacity(t.utterances.len() + 16);
    let mut utt_item = Vec::with_capacity(t.utterances.len());
    let mut y = 10.0f32;
    let mut prev: Option<(f64, f64)> = None;
    for (i, u) in t.utterances.iter().enumerate() {
        let abs = rec.start + u.start;
        let divider = match prev {
            None => Some(format!(
                "{} - {}",
                timefmt::long_date(abs),
                timefmt::fmt(abs, "%H:%M")
            )),
            Some((prev_end, prev_abs)) => {
                let gap = u.start - prev_end;
                let (d0, d1) = (naive_from_ts(prev_abs), naive_from_ts(abs));
                if d0.date() != d1.date() {
                    Some(format!(
                        "{} - {}",
                        timefmt::long_date(abs),
                        timefmt::fmt(abs, "%H:%M")
                    ))
                } else if gap >= PAUSE_DIVIDER_S {
                    Some(format!(
                        "{}  -  {} pause",
                        timefmt::fmt(abs, "%H:%M"),
                        timefmt::duration(gap)
                    ))
                } else if d0.format("%H").to_string() != d1.format("%H").to_string() {
                    Some(timefmt::fmt(abs, "%H:00"))
                } else {
                    None
                }
            }
        };
        let gap = prev.map(|(e, _)| u.start - e).unwrap_or(f64::INFINITY);
        let cluster_start = divider.is_some() || gap >= CLUSTER_GAP_S;
        if let Some(label) = divider {
            y += if i == 0 { 0.0 } else { 10.0 };
            items.push(ConvItem {
                y,
                h: DIVIDER_H,
                kind: ItemKind::Divider { label },
            });
            y += DIVIDER_H + 8.0;
        } else {
            y += if cluster_start { 12.0 } else { 3.0 };
        }
        let text = if u.text.is_empty() {
            "...".to_string()
        } else {
            u.text.clone()
        };
        let youtube = is_youtube_speaker(u.speaker.as_deref());
        let text_color = if youtube { pal.text_youtube } else { pal.text };
        let galley = painter.layout(text, font.clone(), text_color, max_text_w);
        let meta = match u.speaker.as_deref() {
            Some(sp) if !sp.is_empty() => {
                format!("{} · {}   {}", sp, timefmt::hms(abs), timefmt::offset(u.start))
            }
            _ => format!("{}   {}", timefmt::hms(abs), timefmt::offset(u.start)),
        };
        let meta_w = painter
            .layout_no_wrap(meta.clone(), meta_font.clone(), pal.meta)
            .size()
            .x;
        let w = galley.size().x.max(meta_w) + PAD.x * 2.0;
        let h = galley.size().y + META_H + PAD.y * 2.0;
        utt_item.push(items.len());
        items.push(ConvItem {
            y,
            h,
            kind: ItemKind::Bubble {
                utt: i,
                galley,
                meta,
                cluster_start,
                width: w,
            },
        });
        y += h;
        prev = Some((u.end.max(u.start), abs));
    }
    ConvLayout {
        record: id,
        transcript: Arc::as_ptr(t),
        width,
        dark,
        items,
        utt_item,
        total_h: y + 60.0,
    }
}

fn confidence_job(t: &Transcript, utt: usize, pal: &Palette, wrap: f32) -> Option<LayoutJob> {
    let u = &t.utterances[utt];
    let words = &t.words[u.words.clone()];
    if words.is_empty() || words.iter().all(|w| w.conf.is_none()) {
        return None;
    }
    let mut job = LayoutJob::default();
    job.wrap.max_width = wrap;
    for (i, w) in words.iter().enumerate() {
        let low = w.conf.is_some_and(|c| c < LOW_CONF);
        let color = if low {
            pal.text.gamma_multiply(0.38)
        } else {
            pal.text
        };
        let sep = if i == 0 { "" } else { " " };
        job.append(
            &format!("{sep}{}", w.text.trim()),
            0.0,
            TextFormat {
                font_id: FontId::proportional(TEXT_SIZE),
                color,
                ..Default::default()
            },
        );
    }
    Some(job)
}

impl BrowserApp {
    pub(crate) fn conversation_ui(&mut self, ui: &mut egui::Ui) {
        self.sel.hover_ts = None;
        let Some(id) = self.sel.record else {
            ui.centered_and_justified(|ui| {
                ui.label(
                    RichText::new("Select a transcript in the list or on the timeline")
                        .weak()
                        .size(16.0),
                );
            });
            return;
        };
        let ctx = ui.ctx().clone();
        let rec = self.store.get(id).clone();
        self.conversation_header(ui, id, &rec);
        ui.separator();

        let transcript = self.loader.get_or_request(id, &rec, &ctx);
        let Some(t) = transcript else {
            if let Some(err) = self.loader.errors.get(&id) {
                ui.colored_label(
                    Color32::from_rgb(220, 90, 90),
                    format!("Failed to load transcript: {err}"),
                );
            } else {
                ui.horizontal(|ui| {
                    ui.spinner();
                    ui.label("Loading transcript...");
                });
            }
            return;
        };
        if t.utterances.is_empty() {
            ui.label(RichText::new("This transcript has no segments.").weak());
            return;
        }

        let width = ui.available_width().floor();
        let dark = ui.visuals().dark_mode;
        let stale = self.conv_layout.as_ref().is_none_or(|l| {
            l.record != id
                || l.transcript != Arc::as_ptr(&t)
                || (l.width - width).abs() > 0.5
                || l.dark != dark
        });
        if stale {
            self.conv_layout = Some(build_layout(ui.painter(), id, &rec, &t, width, dark));
        }
        let layout = self.conv_layout.take().expect("layout");

        let mut scroll = egui::ScrollArea::vertical()
            .id_salt(("conv", id))
            .auto_shrink(false);
        if let Some(target) = self.sel.conv_target.take()
            && let Some(ui_idx) = t.utterance_at(target)
        {
            let item = &layout.items[layout.utt_item[ui_idx]];
            scroll = scroll.vertical_scroll_offset((item.y - 90.0).max(0.0));
            if target > 0.0 {
                self.sel.conv_highlight = Some(ui_idx);
            }
        }

        let pal = palette(dark);
        let mut hovered: Option<usize> = None;
        let mut clicked: Option<usize> = None;
        let highlight = self.sel.conv_highlight;
        scroll.show_viewport(ui, |ui, viewport| {
            let (rect, _) = ui.allocate_exact_size(vec2(width, layout.total_h), Sense::hover());
            let origin = rect.min;
            let painter = ui.painter();
            let rail_x = origin.x + RAIL_X;
            painter.vline(
                rail_x,
                (origin.y + viewport.min.y)
                    ..=(origin.y + viewport.max.y.min(layout.total_h - 40.0)),
                Stroke::new(2.0, pal.rail),
            );
            let first = layout
                .items
                .partition_point(|it| it.y + it.h < viewport.min.y);
            for item in layout.items[first..]
                .iter()
                .take_while(|it| it.y <= viewport.max.y)
            {
                let top = origin.y + item.y;
                match &item.kind {
                    ItemKind::Divider { label } => {
                        let g = painter.layout_no_wrap(
                            label.clone(),
                            FontId::proportional(11.5),
                            pal.chip_text,
                        );
                        let cx = origin.x + (BUBBLE_LEFT + width) * 0.5;
                        let chip = Rect::from_center_size(
                            pos2(cx, top + item.h * 0.5),
                            g.size() + vec2(20.0, 8.0),
                        );
                        let line = Stroke::new(1.0, pal.rail);
                        painter.hline(
                            (origin.x + 8.0)..=(chip.left() - 8.0),
                            chip.center().y,
                            line,
                        );
                        painter.hline(
                            (chip.right() + 8.0)..=(origin.x + width - 8.0),
                            chip.center().y,
                            line,
                        );
                        painter.rect_filled(chip, 10.0, pal.chip);
                        painter.galley(chip.center() - g.size() * 0.5, g, pal.chip_text);
                    }
                    ItemKind::Bubble {
                        utt,
                        galley,
                        meta,
                        cluster_start,
                        width: bw,
                    } => {
                        let utt = *utt;
                        let u_ref = &t.utterances[utt];
                        let youtube = is_youtube_speaker(u_ref.speaker.as_deref());
                        let max_bubble_w = (rect.width() - BUBBLE_LEFT - 16.0).max(80.0);
                        let bubble_w = (*bw).min(max_bubble_w);
                        let left = if youtube {
                            (origin.x + rect.width() - 16.0 - bubble_w).max(origin.x + BUBBLE_LEFT)
                        } else {
                            origin.x + BUBBLE_LEFT
                        };
                        let r = Rect::from_min_size(pos2(left, top), vec2(bubble_w, item.h));
                        let resp =
                            ui.interact(r, ui.scope_id().with(("bubble", utt)), Sense::click());
                        let is_hl = highlight == Some(utt);
                        let fill = if is_hl {
                            pal.accent
                        } else if youtube {
                            if resp.hovered() {
                                pal.bubble_youtube_hover
                            } else {
                                pal.bubble_youtube
                            }
                        } else if resp.hovered() {
                            pal.bubble_hover
                        } else {
                            pal.bubble
                        };
                        painter.rect_filled(r, 17.0, fill);
                        let text_pos = r.min + PAD;
                        let hover_job = if resp.hovered() && !is_hl {
                            confidence_job(&t, utt, &pal, galley.size().x + 1.0)
                        } else {
                            None
                        };
                        let body_color = if youtube { pal.text_youtube } else { pal.text };
                        if let Some(job) = hover_job {
                            painter.galley(text_pos, painter.layout_job(job), body_color);
                        } else if is_hl {
                            painter.galley_with_override_text_color(
                                text_pos,
                                galley.clone(),
                                Color32::WHITE,
                            );
                        } else {
                            painter.galley(text_pos, galley.clone(), body_color);
                        }
                        let meta_color = if is_hl {
                            Color32::from_white_alpha(200)
                        } else {
                            pal.meta
                        };
                        painter.text(
                            pos2(r.min.x + PAD.x, r.max.y - PAD.y + 1.0),
                            Align2::LEFT_BOTTOM,
                            meta,
                            FontId::proportional(10.5),
                            meta_color,
                        );
                        let dot = Pos2::new(rail_x, top + 13.0);
                        painter.circle_filled(
                            dot,
                            if *cluster_start { 4.5 } else { 2.5 },
                            if is_hl { pal.accent } else { pal.meta },
                        );
                        if *cluster_start {
                            let u = &t.utterances[utt];
                            painter.text(
                                pos2(rail_x - 9.0, dot.y),
                                Align2::RIGHT_CENTER,
                                timefmt::hms(rec.start + u.start),
                                FontId::monospace(10.0),
                                pal.meta,
                            );
                        }
                        if resp.hovered() {
                            hovered = Some(utt);
                        }
                        if resp.clicked() {
                            clicked = Some(utt);
                        }
                        let u = &t.utterances[utt];
                        resp.context_menu(|ui| {
                            if ui.button("Copy text").clicked() {
                                ui.ctx().copy_text(u.text.clone());
                                ui.close();
                            }
                            if ui.button("Copy with timestamp").clicked() {
                                ui.ctx().copy_text(format!(
                                    "[{}] {}",
                                    timefmt::datetime(rec.start + u.start),
                                    u.text
                                ));
                                ui.close();
                            }
                            if ui.button("Copy whole transcript").clicked() {
                                ui.ctx().copy_text(transcript_with_times(&rec, &t));
                                ui.close();
                            }
                            ui.separator();
                            ui.label(
                                RichText::new(format!(
                                    "{} - {}  ({:.1}s){}",
                                    timefmt::offset(u.start),
                                    timefmt::offset(u.end),
                                    u.end - u.start,
                                    u.conf.map(|c| format!("  conf {c:.2}")).unwrap_or_default()
                                ))
                                .small()
                                .weak(),
                            );
                        });
                    }
                }
            }
        });
        if let Some(u) = hovered {
            self.sel.hover_ts = Some(rec.start + t.utterances[u].start);
        }
        if let Some(u) = clicked {
            self.sel.conv_highlight = Some(u);
            self.sel.timeline_reveal = Some(rec.start + t.utterances[u].start);
        }
        self.conv_layout = Some(layout);
    }

    fn conversation_header(&mut self, ui: &mut egui::Ui, id: RecordId, rec: &RecordSummary) {
        ui.add_space(4.0);
        ui.horizontal(|ui| {
            ui.label(RichText::new(&rec.base).heading().strong());
            if rec.archived {
                ui.label(
                    RichText::new("archived")
                        .small()
                        .color(Color32::from_rgb(200, 160, 80)),
                );
            }
        });
        ui.horizontal_wrapped(|ui| {
            ui.label(format!(
                "{}  {} - {}",
                timefmt::long_date(rec.start),
                timefmt::hms(rec.start),
                timefmt::hms(rec.end())
            ));
            ui.label(RichText::new(timefmt::duration(rec.duration)).strong());
            ui.label(format!("{} words", rec.n_words));
            ui.label(RichText::new(&rec.source).color(self.source_color(&rec.source)));
            time_source_badge(ui, rec);
            if let Some(m) = rec.model.as_deref().or(rec.backend.as_deref()) {
                ui.label(RichText::new(m).small().weak());
            }
            if let Some(l) = &rec.language {
                ui.label(RichText::new(l).small().weak());
            }
            if let Some(c) = rec.mean_conf {
                ui.label(RichText::new(format!("conf {c:.2}")).small().weak());
            }
        });
        ui.horizontal(|ui| {
            let (prev, next) = self.store.neighbors(id);
            if ui
                .add_enabled(prev.is_some(), egui::Button::new("< Prev"))
                .on_hover_text("Alt+Up")
                .clicked()
            {
                self.select(prev.unwrap(), None, SelectOrigin::Data);
                self.sel.reveal_in_data = true;
            }
            if ui
                .add_enabled(next.is_some(), egui::Button::new("Next >"))
                .on_hover_text("Alt+Down")
                .clicked()
            {
                self.select(next.unwrap(), None, SelectOrigin::Data);
                self.sel.reveal_in_data = true;
            }
            if ui.button("Zoom timeline").clicked() {
                self.zoom_to_record(id);
            }
            let path = rec.primary_artifact().path.clone();
            let on_disk = !self.is_archive_mode() || path.exists();
            if ui
                .add_enabled(on_disk, egui::Button::new("Show in folder"))
                .on_disabled_hover_text("Original file is not on this computer (archive)")
                .clicked()
            {
                open_in_file_manager(&path);
            }
            let loaded = self.loader.peek(id);
            if ui
                .add_enabled(loaded.is_some(), egui::Button::new("Copy transcript"))
                .clicked()
                && let Some(t) = loaded
            {
                ui.ctx().copy_text(transcript_with_times(rec, &t));
            }
        });
    }
}

fn transcript_with_times(rec: &RecordSummary, t: &Transcript) -> String {
    let mut out = String::new();
    for u in &t.utterances {
        out.push_str(&format!(
            "[{}] {}\n",
            timefmt::hms(rec.start + u.start),
            u.text
        ));
    }
    out
}
