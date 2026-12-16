---
name: Cohere model dropdown
overview: Replace the free-text model field with a fixed QComboBox of `cohere-transcribe-2` / `cohere-transcribe-2-nano` whenever the Cohere backend is selected in the PyQt transcription settings UIs.
todos:
  - id: add-constant
    content: Add COHERE_MODEL_CHOICES to scripts/gui/preferences.py
    status: completed
  - id: settings-dialog
    content: Wire Cohere model QComboBox + stack in SettingsDialog
    status: completed
  - id: transcribe-dialog
    content: Same model stack/combo behavior in TranscribeConfigDialog
    status: completed
  - id: tests
    content: Update test_settings_dialog.py for combo vs line-edit
    status: completed
isProject: false
---

# Cohere model dropdown

## Context

Offline transcription GUIs currently use a free-text [`QLineEdit`](scripts/gui/settings_dialog.py) for **Model** in both:

- [`scripts/gui/settings_dialog.py`](scripts/gui/settings_dialog.py) (`SettingsDialog` transcription tab)
- [`scripts/gui/dialogs.py`](scripts/gui/dialogs.py) (`TranscribeConfigDialog`)

When backend is Cohere, `_on_backend_changed` only updates the placeholder to `COHERE_MODEL_PLACEHOLDER`. Live mic already lists both Cohere ids in `LIVE_MODEL_CHOICES`; this change is for the **PyQt backend + model** path only.

## Approach

Use a `QStackedWidget` with two pages so non-Cohere backends keep free-text entry:

1. **Page 0 – Cohere**: readonly `QComboBox` with exactly:
   - `cohere-transcribe-2`
   - `cohere-transcribe-2-nano`
2. **Page 1 – other backends**: existing `QLineEdit` behavior (placeholders / swap defaults unchanged for Crisper and OpenAI)

On `_on_backend_changed`:
- Cohere → show combo page; if current model is one of the two choices, select it; otherwise select `DEFAULT_TRANSCRIBE_MODEL` (`cohere-transcribe-2`). Also keep the existing swap-from logic so switching into Cohere from Whisper/Crisper defaults correctly.
- Crisper / OpenAI → show line-edit page; preserve current text when leaving Cohere by writing the combo selection into the line edit before switching (so round-trips don’t lose the chosen Cohere id if the user switches away and back).

Getters (`transcribe_model()` / `model_name()`) read from the visible page (combo `currentData`/`currentText` vs line-edit text), still falling back to `DEFAULT_TRANSCRIBE_MODEL` when empty.

## Shared constant

Add to [`scripts/gui/preferences.py`](scripts/gui/preferences.py) next to the existing Cohere defaults:

```python
COHERE_MODEL_CHOICES = (
    "cohere-transcribe-2",
    "cohere-transcribe-2-nano",
)
```

Import and reuse in both dialogs (and tests). Keep `COHERE_MODEL_PLACEHOLDER` unused for the Cohere path, or drop its use once the combo replaces free text for Cohere.

## Tests

Update [`tests/test_settings_dialog.py`](tests/test_settings_dialog.py):

- Assert Cohere default dialog exposes a combo containing both model ids and selects `DEFAULT_TRANSCRIBE_MODEL`.
- Assert switching backend to OpenAI/Crisper shows the line edit again and getters still work.
- Remove/replace assertions that depend on `_model_edit.placeholderText() == COHERE_MODEL_PLACEHOLDER` for the Cohere default case.

## Out of scope

- Live Tk settings (`LIVE_MODEL_CHOICES`) — already includes both models.
- Backend loading / `cohere_backend.py` aliases — unchanged; combo values are already valid resolve ids.