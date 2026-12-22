//! Right panel: planner-style vertical timeline. Wall-clock time runs down the
//! y-axis (most recent at the bottom); Ctrl+wheel zooms around the cursor.

use std::collections::HashMap;

use chrono::{Datelike, NaiveDate, Weekday};
use egui::text::LayoutJob;
use egui::{
    Align2, Color32, CursorIcon, FontId, Rect, RichText, Sense, Shape, Stroke, StrokeKind,
    TextFormat, pos2, vec2,
};

use crate::app::{BrowserApp, SelectOrigin, record_tooltip};
use crate::model::{Ts, naive_from_ts, now_ts, ts_from_naive};
use crate::store::RecordId;
use crate::timefmt;

pub const MAX_PPS: f64 = 400.0;
const MAX_SPAN_S: f64 = 40.0 * 365.0 * 86_400.0;
const GUTTER: f32 = 74.0;
const DAY: f64 = 86_400.0;
const TICK_STEPS: [f64; 18] = [
    1.0, 2.0, 5.0, 10.0, 15.0, 30.0, 60.0, 120.0, 300.0, 600.0, 900.0, 1800.0, 3600.0, 7200.0,
    10_800.0, 21_600.0, 43_200.0, DAY,
];
const LABEL_MIN_PX: f64 = 46.0;
const MINOR_MIN_PX: f64 = 9.0;
const LOAD_MIN_BLOCK_PX: f32 = 140.0;
const MAX_LOADS_PER_FRAME: usize = 3;

fn scale_label(pps: f64) -> String {
    let secs_per_100px = 100.0 / pps;
    format!("100 px = {}", timefmt::duration(secs_per_100px))
}

fn month_start(d: NaiveDate) -> NaiveDate {
    NaiveDate::from_ymd_opt(d.year(), d.month(), 1).unwrap_or(d)
}

fn next_month(d: NaiveDate) -> NaiveDate {
    let (y, m) = if d.month() == 12 {
        (d.year() + 1, 1)
    } else {
        (d.year(), d.month() + 1)
    };
    NaiveDate::from_ymd_opt(y, m, 1).unwrap_or(d)
}

fn date_ts(d: NaiveDate) -> Ts {
    ts_from_naive(d.and_hms_opt(0, 0, 0).unwrap_or_default())
}

struct Theme {
    band_a: Color32,
    band_b: Color32,
    weekend: Color32,
    gutter: Color32,
    grid_minor: Color32,
    grid_major: Color32,
    day_line: Color32,
    label: Color32,
    label_strong: Color32,
    now: Color32,
    hover: Color32,
}

fn theme(dark: bool) -> Theme {
    if dark {
        Theme {
            band_a: Color32::from_rgb(27, 28, 31),
            band_b: Color32::from_rgb(33, 34, 38),
            weekend: Color32::from_rgb(36, 32, 40),
            gutter: Color32::from_rgb(22, 23, 25),
            grid_minor: Color32::from_white_alpha(10),
            grid_major: Color32::from_white_alpha(26),
            day_line: Color32::from_white_alpha(70),
            label: Color32::from_gray(140),
            label_strong: Color32::from_gray(215),
            now: Color32::from_rgb(255, 69, 58),
            hover: Color32::from_rgb(10, 132, 255),
        }
    } else {
        Theme {
            band_a: Color32::from_rgb(252, 252, 253),
            band_b: Color32::from_rgb(244, 245, 248),
            weekend: Color32::from_rgb(246, 242, 250),
            gutter: Color32::from_rgb(238, 239, 242),
            grid_minor: Color32::from_black_alpha(10),
            grid_major: Color32::from_black_alpha(28),
            day_line: Color32::from_black_alpha(80),
            label: Color32::from_gray(110),
            label_strong: Color32::from_gray(30),
            now: Color32::from_rgb(230, 40, 30),
            hover: Color32::from_rgb(0, 122, 255),
        }
    }
}

impl BrowserApp {
    pub(crate) fn timeline_ui(&mut self, ui: &mut egui::Ui) {
        ui.add_space(4.0);
        ui.horizontal_wrapped(|ui| {
            if ui
                .button("Latest")
                .on_hover_text("Scroll to the most recent transcript")
                .clicked()
            {
                self.jump_latest();
            }
            if ui.button("Today").clicked() {
                let today = date_ts(chrono::Local::now().date_naive());
                let h = f64::from(self.timeline.view_height.max(100.0));
                self.timeline.pps = h / DAY;
                self.timeline.t_top = today;
            }
            if ui.button("Fit all").clicked() {
                self.fit_all();
            }
            if ui
                .add_enabled(self.sel.record.is_some(), egui::Button::new("Selection"))
                .clicked()
                && let Some(id) = self.sel.record
            {
                self.zoom_to_record(id);
            }
            ui.label(RichText::new(scale_label(self.timeline.pps)).small().weak());
        });
        ui.label(
            RichText::new(
                "Ctrl+wheel: zoom at cursor  -  wheel / drag: scroll  -  double-click: zoom in",
            )
            .small()
            .weak(),
        );
        ui.add_space(2.0);

        let (resp, painter) = ui.allocate_painter(ui.available_size(), Sense::click_and_drag());
        let rect = resp.rect;
        self.timeline.view_height = rect.height();
        if !self.timeline.initialized && self.store.span.is_some() {
            self.fit_recent();
        }

        self.timeline_input(ui, &resp, rect);

        let tl = &self.timeline;
        let (t_top, pps) = (tl.t_top, tl.pps);
        let t_bot = t_top + f64::from(rect.height()) / pps;
        let y_of = |t: Ts| -> f32 {
            (f64::from(rect.top()) + ((t - t_top) * pps).clamp(-1e7, 1e7)) as f32
        };
        let th = theme(ui.visuals().dark_mode);
        let content = Rect::from_x_y_ranges(
            (rect.left() + GUTTER + 3.0)..=(rect.right() - 4.0),
            rect.y_range(),
        );
        let painter = painter.with_clip_rect(rect);

        // --- background: day bands or month bands -------------------------------------------
        let day_px = DAY * pps;
        if day_px >= 10.0 {
            let d0 = (t_top / DAY).floor() as i64;
            let d1 = (t_bot / DAY).floor() as i64;
            for d in d0..=d1 {
                let ts = d as f64 * DAY;
                let (y0, y1) = (y_of(ts), y_of(ts + DAY));
                let date = naive_from_ts(ts).date();
                let weekend = matches!(date.weekday(), Weekday::Sat | Weekday::Sun);
                let fill = if weekend {
                    th.weekend
                } else if d % 2 == 0 {
                    th.band_a
                } else {
                    th.band_b
                };
                painter.rect_filled(
                    Rect::from_x_y_ranges(
                        rect.x_range(),
                        y0.max(rect.top())..=y1.min(rect.bottom()),
                    ),
                    0.0,
                    fill,
                );
            }
        } else {
            let start = month_start(naive_from_ts(t_top).date());
            let end = naive_from_ts(t_bot).date();
            let mut m = start;
            let mut idx = 0usize;
            while m <= end && idx < 2000 {
                let nm = next_month(m);
                let (y0, y1) = (y_of(date_ts(m)), y_of(date_ts(nm)));
                let fill = if (m.year() * 12 + m.month() as i32) % 2 == 0 {
                    th.band_a
                } else {
                    th.band_b
                };
                painter.rect_filled(
                    Rect::from_x_y_ranges(
                        rect.x_range(),
                        y0.max(rect.top())..=y1.min(rect.bottom()),
                    ),
                    0.0,
                    fill,
                );
                m = nm;
                idx += 1;
            }
        }
        painter.rect_filled(
            Rect::from_x_y_ranges(rect.left()..=(rect.left() + GUTTER), rect.y_range()),
            0.0,
            th.gutter,
        );

        // --- grid lines and time labels ------------------------------------------------------
        let minor = TICK_STEPS
            .iter()
            .copied()
            .find(|s| s * pps >= MINOR_MIN_PX && *s < DAY);
        let major = TICK_STEPS
            .iter()
            .copied()
            .find(|s| s * pps >= LABEL_MIN_PX && *s < DAY);
        if let Some(step) = minor {
            let mut k = (t_top / step).ceil();
            while k * step <= t_bot {
                let t = k * step;
                let is_major = major.is_some_and(|m| (t / m).fract().abs() < 1e-9);
                if !is_major && (t / DAY).fract().abs() > 1e-9 {
                    painter.hline(content.x_range(), y_of(t), Stroke::new(1.0, th.grid_minor));
                }
                k += 1.0;
            }
        }
        if let Some(step) = major {
            let mut k = (t_top / step).ceil();
            while k * step <= t_bot {
                let t = k * step;
                let y = y_of(t);
                if (t / DAY).fract().abs() > 1e-9 {
                    let hourly = (t / 3600.0).fract().abs() < 1e-9;
                    let label = if step < 60.0 {
                        timefmt::hms(t)
                    } else {
                        timefmt::hm(t)
                    };
                    painter.hline(content.x_range(), y, Stroke::new(1.0, th.grid_major));
                    painter.text(
                        pos2(rect.left() + GUTTER - 6.0, y),
                        Align2::RIGHT_CENTER,
                        label,
                        FontId::monospace(10.5),
                        if hourly { th.label_strong } else { th.label },
                    );
                }
                k += 1.0;
            }
        }

        // --- day / month boundary lines + labels -----------------------------------------
        if day_px >= 10.0 {
            let d0 = (t_top / DAY).floor() as i64;
            let d1 = (t_bot / DAY).floor() as i64;
            for d in d0..=d1 {
                let ts = d as f64 * DAY;
                let y = y_of(ts);
                if y >= rect.top() - 1.0 {
                    painter.hline(rect.x_range(), y, Stroke::new(1.5, th.day_line));
                }
                if day_px >= 26.0 && y >= rect.top() {
                    let label = if major.is_some() {
                        timefmt::fmt(ts, "%a %b %-d")
                    } else {
                        timefmt::fmt(ts, "%a %-d")
                    };
                    painter.text(
                        pos2(rect.left() + GUTTER - 6.0, y + 2.0),
                        Align2::RIGHT_TOP,
                        label,
                        FontId::proportional(11.0),
                        th.label_strong,
                    );
                }
            }
        } else {
            let mut m = month_start(naive_from_ts(t_top).date());
            let end = naive_from_ts(t_bot).date();
            let month_px = 30.0 * day_px;
            let mut guard = 0;
            while m <= end && guard < 2000 {
                let y = y_of(date_ts(m));
                let jan = m.month() == 1;
                if jan || month_px >= 4.0 {
                    painter.hline(
                        rect.x_range(),
                        y,
                        Stroke::new(if jan { 2.0 } else { 1.0 }, th.day_line),
                    );
                }
                let label = if month_px >= 16.0 {
                    Some(m.format(if jan { "%b %Y" } else { "%b" }).to_string())
                } else if jan {
                    Some(m.format("%Y").to_string())
                } else {
                    None
                };
                if let Some(label) = label {
                    painter.text(
                        pos2(rect.left() + GUTTER - 6.0, y + 2.0),
                        Align2::RIGHT_TOP,
                        label,
                        FontId::proportional(11.0),
                        if jan { th.label_strong } else { th.label },
                    );
                }
                m = next_month(m);
                guard += 1;
            }
        }

        // --- transcript blocks ---------------------------------------------------------------
        let pointer = ui
            .input(|i| i.pointer.hover_pos())
            .filter(|p| rect.contains(*p));
        let mut hovered: Option<RecordId> = None;
        let mut loads: Vec<RecordId> = Vec::new();
        let ids: Vec<RecordId> = self.store.query(t_top, t_bot).collect();
        let dense = ids.len() > 4000;
        // Fills go into one reserved slot so every block's text paints above every block.
        let fills_slot = painter.add(Shape::Noop);
        let mut fills: Vec<Shape> = Vec::with_capacity(ids.len() * 2);
        let mut selected_outline: Option<Shape> = None;
        // Lanes are capped, so blocks can overlap; ids arrive in start order.
        let mut text_free_y: HashMap<(u8, u8), f32> = HashMap::new();
        for &id in &ids {
            let r = &self.store.records[id as usize];
            let (lane, n) = self.store.lanes[id as usize];
            let w = content.width() / f32::from(n.max(1));
            let x0 = content.left() + w * f32::from(lane);
            let y0 = y_of(r.start);
            let y1 = y_of(r.end()).max(y0 + 2.5);
            let block = Rect::from_min_max(pos2(x0 + 1.0, y0), pos2(x0 + w - 2.0, y1));
            let selected = self.sel.record == Some(id);
            let base_color = self.source_color(&r.source);
            let is_hover = pointer.is_some_and(|p| block.expand(1.0).contains(p));
            if is_hover {
                hovered = Some(id);
            }
            let fill = if selected {
                base_color.gamma_multiply(0.85)
            } else if r.archived {
                base_color.gamma_multiply(0.25)
            } else {
                base_color.gamma_multiply(if is_hover { 0.7 } else { 0.5 })
            };
            let radius = if dense || block.height() < 6.0 {
                1.0
            } else {
                4.0
            };
            fills.push(Shape::rect_filled(block, radius, fill));
            if selected {
                selected_outline = Some(Shape::rect_stroke(
                    block,
                    radius,
                    Stroke::new(2.0, th.label_strong),
                    StrokeKind::Outside,
                ));
            } else if !dense && block.height() >= 6.0 {
                fills.push(Shape::rect_stroke(
                    block,
                    radius,
                    Stroke::new(1.0, base_color),
                    StrokeKind::Inside,
                ));
            }
            if r.time_source.is_estimated() && block.height() >= 8.0 {
                painter.text(
                    block.right_top() + vec2(-4.0, 2.0),
                    Align2::RIGHT_TOP,
                    "~",
                    FontId::proportional(11.0),
                    th.label,
                );
            }

            // Level of detail: title -> preview -> utterances at their own times.
            let vis = block.intersect(rect);
            if vis.height() < 17.0 || block.width() < 46.0 {
                continue;
            }
            let text_color = th.label_strong;
            let clip = painter.with_clip_rect(vis.shrink2(vec2(4.0, 1.0)));
            let title = format!(
                "{}  {}  ({})",
                timefmt::hm(r.start),
                r.base,
                timefmt::duration(r.duration)
            );
            let title_y = vis.top().max(block.top()) + 2.0;
            let lane_free = text_free_y.entry((lane, n)).or_insert(f32::NEG_INFINITY);
            if title_y < *lane_free {
                continue;
            }
            *lane_free = vis.bottom();
            clip.text(
                pos2(block.left() + 6.0, title_y),
                Align2::LEFT_TOP,
                title,
                FontId::proportional(11.5),
                text_color,
            );
            if vis.height() < 36.0 {
                continue;
            }
            if block.height() >= LOAD_MIN_BLOCK_PX
                && loads.len() < MAX_LOADS_PER_FRAME
                && !self.loader.is_pending(id)
            {
                loads.push(id);
            }
            let body_top = title_y + 16.0;
            let wrap = (block.width() - 12.0).max(20.0);
            let transcript = self.loader.peek(id);
            let mut drew_utterances = false;
            if let Some(t) = transcript.as_ref().filter(|t| !t.utterances.is_empty())
                && block.height() >= 60.0
            {
                // Greedy placement: each utterance sits at its own time; when they are
                // denser than a text line, later ones are skipped until space frees up.
                drew_utterances = true;
                let off_top = t_top - r.start;
                let first = t
                    .utterances
                    .partition_point(|u| u.end < off_top)
                    .saturating_sub(1);
                let mut free_y = body_top;
                let mut drawn = 0;
                for (k, u) in t.utterances.iter().enumerate().skip(first) {
                    let uy = y_of(r.start + u.start).max(body_top);
                    if uy > vis.bottom() || drawn >= 300 {
                        break;
                    }
                    if uy < free_y {
                        continue;
                    }
                    let next_y = t
                        .utterances
                        .get(k + 1)
                        .map(|n| y_of(r.start + n.start))
                        .unwrap_or(vis.bottom())
                        .min(vis.bottom());
                    let mut job = LayoutJob::default();
                    job.wrap.max_width = wrap;
                    let stamp = block.width() >= 170.0;
                    if stamp {
                        job.append(
                            &timefmt::hms(r.start + u.start),
                            0.0,
                            TextFormat {
                                font_id: FontId::monospace(9.5),
                                color: th.label,
                                ..Default::default()
                            },
                        );
                    }
                    job.append(
                        &u.text,
                        if stamp { 6.0 } else { 0.0 },
                        TextFormat {
                            font_id: FontId::proportional(12.0),
                            color: text_color,
                            ..Default::default()
                        },
                    );
                    let g = clip.layout_job(job);
                    let line_h = g.rows.first().map(|r| r.height()).unwrap_or(14.0);
                    let h = g.size().y.min((next_y - uy).max(line_h));
                    let utt_clip =
                        clip.with_clip_rect(Rect::from_x_y_ranges(vis.x_range(), uy..=uy + h));
                    utt_clip.galley(pos2(block.left() + 6.0, uy), g, text_color);
                    free_y = uy + h + 1.0;
                    drawn += 1;
                }
            }
            if !drew_utterances && !r.preview.is_empty() {
                let g = clip.layout(
                    r.preview.clone(),
                    FontId::proportional(11.0),
                    th.label,
                    wrap,
                );
                let row_h = g.rows.first().map(|r| r.height()).unwrap_or(13.0);
                let fit_rows = ((vis.bottom() - 2.0 - body_top) / row_h).floor();
                if fit_rows >= 1.0 {
                    let preview_clip = clip.with_clip_rect(Rect::from_x_y_ranges(
                        vis.x_range(),
                        body_top..=body_top + fit_rows * row_h,
                    ));
                    preview_clip.galley(pos2(block.left() + 6.0, body_top), g, th.label);
                }
            }
        }
        fills.extend(selected_outline);
        painter.set(fills_slot, Shape::Vec(fills));
        for id in loads {
            let rec = self.store.records[id as usize].clone();
            self.loader.request(id, &rec, ui.ctx());
        }

        // --- overlays: now line, conversation hover, pointer readout, sticky date ----------------
        let now = now_ts();
        if now >= t_top && now <= t_bot {
            let y = y_of(now);
            painter.hline(content.x_range(), y, Stroke::new(1.5, th.now));
            painter.circle_filled(pos2(content.left(), y), 3.5, th.now);
            painter.text(
                pos2(rect.left() + GUTTER - 6.0, y),
                Align2::RIGHT_CENTER,
                "now",
                FontId::proportional(10.5),
                th.now,
            );
        }
        if let Some(ts) = self.sel.hover_ts
            && ts >= t_top
            && ts <= t_bot
        {
            let y = y_of(ts);
            painter.hline(content.x_range(), y, Stroke::new(2.0, th.hover));
            painter.circle_filled(pos2(content.left(), y), 4.0, th.hover);
        }
        if let Some(p) = pointer {
            let t = t_top + f64::from(p.y - rect.top()) / pps;
            painter.hline(
                content.x_range(),
                p.y,
                Stroke::new(1.0, th.hover.gamma_multiply(0.35)),
            );
            let label = if pps >= 0.05 {
                timefmt::hms(t)
            } else if day_px >= 10.0 {
                format!("{} {}", timefmt::fmt(t, "%a"), timefmt::hm(t))
            } else {
                timefmt::fmt(t, "%Y-%m-%d")
            };
            let g = painter.layout_no_wrap(label, FontId::monospace(10.5), Color32::WHITE);
            let chip = Rect::from_min_size(
                pos2(rect.left() + 2.0, p.y - g.size().y * 0.5 - 2.0),
                g.size() + vec2(8.0, 4.0),
            );
            painter.rect_filled(chip, 3.0, th.hover);
            painter.galley(chip.min + vec2(4.0, 2.0), g, Color32::WHITE);
        }
        let sticky = if day_px >= 10.0 {
            timefmt::long_date(t_top)
        } else {
            timefmt::fmt(t_top, "%B %Y")
        };
        let g = painter.layout_no_wrap(sticky, FontId::proportional(12.0), th.label_strong);
        let chip = Rect::from_min_size(
            pos2(content.left() + 4.0, rect.top() + 4.0),
            g.size() + vec2(12.0, 6.0),
        );
        painter.rect_filled(chip, 6.0, th.gutter.gamma_multiply(0.92));
        painter.rect_stroke(
            chip,
            6.0,
            Stroke::new(1.0, th.grid_major),
            StrokeKind::Inside,
        );
        painter.galley(chip.min + vec2(6.0, 3.0), g, th.label_strong);
        if self.store.records.is_empty() {
            painter.text(
                rect.center(),
                Align2::CENTER_CENTER,
                "No transcripts loaded",
                FontId::proportional(14.0),
                th.label,
            );
        }

        // --- interaction results --------------------------------------------------------------
        if let Some(id) = hovered {
            ui.ctx().set_cursor_icon(CursorIcon::PointingHand);
            let r = self.store.records[id as usize].clone();
            let resp = resp
                .clone()
                .on_hover_ui_at_pointer(|ui| record_tooltip(ui, &r));
            if resp.clicked()
                && let Some(p) = resp.interact_pointer_pos()
            {
                let t = t_top + f64::from(p.y - rect.top()) / pps;
                let offset = (t - r.start).clamp(0.0, r.duration.max(0.0));
                self.select(id, Some(offset), SelectOrigin::Timeline);
            }
        }
    }

    fn timeline_input(&mut self, ui: &egui::Ui, resp: &egui::Response, rect: Rect) {
        let tl = &mut self.timeline;
        let h = f64::from(rect.height().max(50.0));
        let min_pps = h / MAX_SPAN_S;
        let anchor_zoom = |tl: &mut crate::app::TimelineState, y: f32, factor: f64| {
            let dy = f64::from(y - rect.top());
            let t_anchor = tl.t_top + dy / tl.pps;
            tl.pps = (tl.pps * factor).clamp(min_pps, MAX_PPS);
            tl.t_top = t_anchor - dy / tl.pps;
        };

        if let Some(t) = self.sel.timeline_reveal.take() {
            let vs = h / tl.pps;
            if t < tl.t_top + 0.05 * vs || t > tl.t_top + 0.95 * vs {
                tl.t_top = t - 0.35 * vs;
            }
        }

        if resp.hovered() {
            let (zoom, scroll, mods, hover) = ui.input(|i| {
                (
                    i.zoom_delta(),
                    i.smooth_scroll_delta,
                    i.modifiers,
                    i.pointer.hover_pos(),
                )
            });
            let y = hover.map(|p| p.y).unwrap_or(rect.center().y);
            if (zoom - 1.0).abs() > 1e-4 {
                anchor_zoom(tl, y, f64::from(zoom));
            } else if mods.ctrl && scroll.y.abs() > 0.0 {
                anchor_zoom(tl, y, f64::from((scroll.y * 0.004).exp()));
            } else if scroll.y.abs() > 0.0 {
                tl.t_top -= f64::from(scroll.y) / tl.pps;
            }
            let keys = ui.input(|i| {
                (
                    i.key_pressed(egui::Key::PageUp),
                    i.key_pressed(egui::Key::PageDown),
                    i.key_pressed(egui::Key::Plus) || i.key_pressed(egui::Key::Equals),
                    i.key_pressed(egui::Key::Minus),
                )
            });
            if keys.0 {
                tl.t_top -= 0.8 * h / tl.pps;
            }
            if keys.1 {
                tl.t_top += 0.8 * h / tl.pps;
            }
            if keys.2 && !mods.ctrl {
                anchor_zoom(tl, y, 1.5);
            }
            if keys.3 && !mods.ctrl {
                anchor_zoom(tl, y, 1.0 / 1.5);
            }
        }
        if resp.dragged() {
            tl.t_top -= f64::from(resp.drag_delta().y) / tl.pps;
        }
        if resp.double_clicked()
            && let Some(p) = resp.interact_pointer_pos()
        {
            anchor_zoom(tl, p.y, 2.5);
        }
        tl.pps = tl.pps.clamp(min_pps, MAX_PPS);
        if let Some((min, max)) = self.store.span {
            let vs = h / tl.pps;
            tl.t_top = tl.t_top.clamp(min - 0.9 * vs, max.max(now_ts()) - 0.1 * vs);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn month_helpers() {
        let d = NaiveDate::from_ymd_opt(2025, 12, 17).unwrap();
        assert_eq!(
            month_start(d),
            NaiveDate::from_ymd_opt(2025, 12, 1).unwrap()
        );
        assert_eq!(next_month(d), NaiveDate::from_ymd_opt(2026, 1, 1).unwrap());
    }

    #[test]
    fn scale_text() {
        assert_eq!(scale_label(100.0 / 3600.0), "100 px = 1h 00m");
    }
}
