---
name: Consolidate auto-transcribe settings
overview: Move the master Auto-transcribe enable checkbox from General onto the Background panel (renamed Auto-transcribe), and grey out the when/how controls when it is off so disabling is obvious and all related options live in one place.
todos:
  - id: move-master-cb
    content: Move auto-transcribe checkbox to Auto-transcribe tab; remove from General; rename Background tab
    status: completed
  - id: gate-controls
    content: Disable when/how controls when master checkbox is off; compose with idle-combo enable logic
    status: completed
  - id: update-tests
    content: Extend test_settings_dialog for master-off disables subordinate widgets
    status: completed
isProject: false
---

# Consolidate auto-transcribe onto one Settings panel

## What’s going on today

The General checkbox and Background radios are already the same feature, split awkwardly:

- **General** → `Auto-transcribe completed recordings` maps to pref `watch_enabled` ([`settings_dialog.py`](whisper-timestamped/scripts/gui/settings_dialog.py) ~152–154; saved in [`main_window.py`](whisper-timestamped/scripts/gui/main_window.py) `_on_settings_clicked`).
- **Background** → only *policy* prefs: `watch_run_when`, `watch_idle_seconds`, `watch_low_priority`. No off switch.
- Runtime already treats `watch_enabled` as the master gate in [`idle.should_start_auto`](whisper-timestamped/scripts/gui/idle.py) and [`_enqueue_auto_transcribe` / `_drain_auto_queue`](whisper-timestamped/scripts/gui/main_window.py). Tray “Auto-transcribe new recordings” toggles the same pref.

So Background never disables auto-transcribe; unchecking General does. That’s the confusion in the screenshots.

```mermaid
flowchart TD
  master[watch_enabled]
  policy[run_when / idle / low_priority]
  master -->|false| stop[Never auto-transcribe]
  master -->|true| policy
  policy --> queue[Drain auto queue]
```

## Approach

UI-only consolidation in [`scripts/gui/settings_dialog.py`](whisper-timestamped/scripts/gui/settings_dialog.py). **No pref key changes**; tray + main_window keep using `dlg.auto_transcribe()`.

1. **Rename tab** `Background` → `Auto-transcribe`.
2. **Move** `_auto_cb` (“Auto-transcribe completed recordings”) from `_build_general_tab` to the top of `_build_background_tab` (above the “When to auto-transcribe” group).
3. **Gate subordinate controls** when the master is off:
   - Disable the “When to auto-transcribe” group (radios, idle combo, low-priority checkbox).
   - Connect `_auto_cb.toggled` → `_sync_auto_transcribe_controls(enabled)`.
   - Idle combo still only enabled when master is on *and* “When idle” is selected (compose with existing `_sync_idle_combo_enabled`).
4. **Leave General** with Exit when finished, Start with Windows, and timezone only.
5. **Tests** in [`tests/test_settings_dialog.py`](whisper-timestamped/tests/test_settings_dialog.py): keep accessor round-trip; add that with `auto_transcribe=False` the when/how widgets are disabled, and toggling the checkbox enables them again.

## Out of scope

- Changing `watch_enabled` / idle defaults or tray menu behavior
- Merging Watch folders into this tab
- Pref migration (keys stay as-is)
