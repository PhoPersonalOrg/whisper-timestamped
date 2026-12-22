//! Left panel: tree (source / day / recording / artifacts) or sortable table.

use egui::{Align, Color32, Layout, RichText, Sense};
use egui_extras::{Column, TableBuilder};

use crate::app::{
    BrowserApp, DataMode, SelectOrigin, open_in_file_manager, record_tooltip, time_source_badge,
};
use crate::model::naive_from_ts;
use crate::store::{RecordId, SortColumn};
use crate::timefmt;

impl BrowserApp {
    pub(crate) fn data_view_ui(&mut self, ui: &mut egui::Ui) {
        ui.add_space(4.0);
        ui.horizontal(|ui| {
            let resp = ui.add(
                egui::TextEdit::singleline(&mut self.search.text)
                    .hint_text("Filter name / source / preview...")
                    .desired_width(ui.available_width() - 150.0),
            );
            let enter = resp.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter));
            if resp.changed() {
                self.apply_search(ui.ctx(), false);
            }
            if enter {
                self.apply_search(ui.ctx(), true);
            }
            let ft = ui
                .checkbox(&mut self.search.full_text, "Full text")
                .on_hover_text("Search inside every transcript (press Enter in the filter box)");
            if ft.changed() {
                self.apply_search(ui.ctx(), true);
            }
            if self.search.is_running() {
                ui.spinner();
            }
        });
        ui.horizontal(|ui| {
            ui.selectable_value(&mut self.settings.data_mode, DataMode::Tree, "Tree");
            ui.selectable_value(&mut self.settings.data_mode, DataMode::Table, "Table");
            ui.separator();
            ui.label(
                RichText::new(format!(
                    "{} of {} transcripts",
                    self.store.visible_count,
                    self.store.records.len()
                ))
                .weak(),
            );
        });
        ui.separator();
        match self.settings.data_mode {
            DataMode::Tree => self.tree_ui(ui),
            DataMode::Table => self.table_ui(ui),
        }
        self.sel.reveal_in_data = false;
    }

    fn tree_ui(&mut self, ui: &mut egui::Ui) {
        let selected = self.sel.record;
        let reveal = self.sel.reveal_in_data;
        let (reveal_source, reveal_date) = match (reveal, selected) {
            (true, Some(id)) => {
                let r = self.store.get(id);
                (Some(r.source.clone()), Some(naive_from_ts(r.start).date()))
            }
            _ => (None, None),
        };
        let mut clicked: Option<RecordId> = None;
        egui::ScrollArea::vertical()
            .id_salt("tree_scroll")
            .auto_shrink(false)
            .show(ui, |ui| {
                for src in &self.store.tree {
                    let color = self.source_color(&src.name);
                    let open_src =
                        (reveal_source.as_deref() == Some(src.name.as_str())).then_some(true);
                    egui::CollapsingHeader::new(
                        RichText::new(format!("{}   ({})", src.name, src.count))
                            .color(color)
                            .strong(),
                    )
                    .id_salt(("src", &src.name))
                    .default_open(true)
                    .open(open_src)
                    .show(ui, |ui| {
                        for day in &src.days {
                            let open_day = (open_src.is_some() && reveal_date == Some(day.date))
                                .then_some(true);
                            let header = format!(
                                "{}   {} - {}",
                                day.date.format("%a %Y-%m-%d"),
                                day.ids.len(),
                                timefmt::duration(day.total_duration)
                            );
                            egui::CollapsingHeader::new(header)
                                .id_salt(("day", &src.name, day.date))
                                .default_open(false)
                                .open(open_day)
                                .show(ui, |ui| {
                                    for &id in &day.ids {
                                        let r = self.store.get(id);
                                        let is_sel = selected == Some(id);
                                        let mut text = RichText::new(format!(
                                            "{}  {}  ({})",
                                            timefmt::hms(r.start),
                                            r.base,
                                            timefmt::duration(r.duration)
                                        ));
                                        if r.time_source.is_estimated() {
                                            text = text.italics();
                                        }
                                        let resp = ui
                                            .selectable_label(is_sel, text)
                                            .on_hover_ui(|ui| record_tooltip(ui, r));
                                        if resp.clicked() {
                                            clicked = Some(id);
                                        }
                                        if is_sel && reveal {
                                            resp.scroll_to_me(Some(Align::Center));
                                        }
                                        artifact_context_menu(&resp, r);
                                        if is_sel {
                                            ui.indent(("arts", id), |ui| {
                                                for a in &r.artifacts {
                                                    let name = a
                                                        .path
                                                        .file_name()
                                                        .and_then(|s| s.to_str())
                                                        .unwrap_or("");
                                                    let primary =
                                                        std::ptr::eq(a, r.primary_artifact());
                                                    let label = RichText::new(format!(
                                                        "{}{}   {}",
                                                        if primary { "* " } else { "" },
                                                        name,
                                                        timefmt::human_bytes(a.size)
                                                    ))
                                                    .small();
                                                    let resp = ui.label(label);
                                                    resp.context_menu(|ui| {
                                                        if ui
                                                            .add_enabled(
                                                                a.path.exists(),
                                                                egui::Button::new(
                                                                    "Show in file manager",
                                                                ),
                                                            )
                                                            .clicked()
                                                        {
                                                            open_in_file_manager(&a.path);
                                                            ui.close();
                                                        }
                                                        if ui.button("Copy path").clicked() {
                                                            ui.ctx().copy_text(
                                                                a.path.display().to_string(),
                                                            );
                                                            ui.close();
                                                        }
                                                    });
                                                }
                                            });
                                        }
                                    }
                                });
                        }
                    });
                }
            });
        if let Some(id) = clicked {
            self.select(id, None, SelectOrigin::Data);
        }
    }

    fn table_ui(&mut self, ui: &mut egui::Ui) {
        let selected = self.sel.record;
        let scroll_row = if self.sel.reveal_in_data {
            selected.and_then(|id| self.store.table_rows.iter().position(|&x| x == id))
        } else {
            None
        };
        let mut clicked: Option<RecordId> = None;
        let mut sort_click: Option<SortColumn> = None;
        let (sort, desc) = (self.settings.sort, self.settings.sort_desc);
        let row_h = 20.0;
        let mut table = TableBuilder::new(ui)
            .id_salt("records_table")
            .striped(true)
            .resizable(true)
            .sense(Sense::click())
            .cell_layout(Layout::left_to_right(Align::Center))
            .column(Column::initial(136.0).at_least(96.0))
            .column(Column::initial(62.0).at_least(40.0))
            .column(Column::initial(54.0).at_least(36.0))
            .column(Column::initial(44.0).at_least(30.0))
            .column(Column::initial(110.0).at_least(50.0))
            .column(Column::initial(64.0).at_least(40.0))
            .column(Column::remainder().at_least(80.0))
            .min_scrolled_height(0.0)
            .auto_shrink(false);
        if let Some(r) = scroll_row {
            table = table.scroll_to_row(r, Some(Align::Center));
        }
        let header = |ui: &mut egui::Ui,
                      label: &str,
                      col: SortColumn,
                      sort_click: &mut Option<SortColumn>| {
            let arrow = if sort == col {
                if desc { " v" } else { " ^" }
            } else {
                ""
            };
            if ui
                .add(
                    egui::Button::new(RichText::new(format!("{label}{arrow}")).strong())
                        .frame(false),
                )
                .clicked()
            {
                *sort_click = Some(col);
            }
        };
        table
            .header(22.0, |mut h| {
                h.col(|ui| header(ui, "Start", SortColumn::Start, &mut sort_click));
                h.col(|ui| header(ui, "Dur", SortColumn::Duration, &mut sort_click));
                h.col(|ui| header(ui, "Words", SortColumn::Words, &mut sort_click));
                h.col(|ui| header(ui, "Conf", SortColumn::Confidence, &mut sort_click));
                h.col(|ui| header(ui, "Source", SortColumn::Source, &mut sort_click));
                h.col(|ui| header(ui, "Time", SortColumn::TimeSource, &mut sort_click));
                h.col(|ui| header(ui, "Name", SortColumn::Name, &mut sort_click));
            })
            .body(|body| {
                let rows = &self.store.table_rows;
                body.rows(row_h, rows.len(), |mut row| {
                    let id = rows[row.index()];
                    let r = self.store.get(id);
                    row.set_selected(selected == Some(id));
                    row.col(|ui| {
                        ui.label(format!(
                            "{} {}",
                            timefmt::fmt(r.start, "%Y-%m-%d"),
                            timefmt::hm(r.start)
                        ));
                    });
                    row.col(|ui| {
                        ui.label(timefmt::duration(r.duration));
                    });
                    row.col(|ui| {
                        ui.label(r.n_words.to_string());
                    });
                    row.col(|ui| {
                        ui.label(r.mean_conf.map(|c| format!("{c:.2}")).unwrap_or_default());
                    });
                    row.col(|ui| {
                        ui.label(RichText::new(&r.source).color(self.source_color(&r.source)));
                    });
                    row.col(|ui| time_source_badge(ui, r));
                    row.col(|ui| {
                        ui.add(egui::Label::new(&r.base).truncate());
                    });
                    let resp = row.response();
                    if resp.clicked() {
                        clicked = Some(id);
                    }
                    let resp = resp.on_hover_ui(|ui| {
                        record_tooltip(ui, r);
                        ui.label(RichText::new(r.dir.display().to_string()).small().weak());
                    });
                    artifact_context_menu(&resp, r);
                });
            });
        if let Some(col) = sort_click {
            if self.settings.sort == col {
                self.settings.sort_desc = !self.settings.sort_desc;
            } else {
                self.settings.sort = col;
                self.settings.sort_desc = matches!(
                    col,
                    SortColumn::Start | SortColumn::Duration | SortColumn::Words
                );
            }
            self.rederive();
        }
        if let Some(id) = clicked {
            self.select(id, None, SelectOrigin::Data);
        }
    }
}

fn artifact_context_menu(resp: &egui::Response, r: &crate::model::RecordSummary) {
    resp.context_menu(|ui| {
        if ui
            .add_enabled(
                r.primary_artifact().path.exists(),
                egui::Button::new("Show in file manager"),
            )
            .clicked()
        {
            open_in_file_manager(&r.primary_artifact().path);
            ui.close();
        }
        if ui.button("Copy path").clicked() {
            ui.ctx()
                .copy_text(r.primary_artifact().path.display().to_string());
            ui.close();
        }
        if ui.button("Copy preview").clicked() {
            ui.ctx().copy_text(r.preview.clone());
            ui.close();
        }
        ui.separator();
        ui.label(
            RichText::new(format!("{} artifacts", r.artifacts.len()))
                .small()
                .color(Color32::GRAY),
        );
    });
}
