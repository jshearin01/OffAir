# Screenshots

All screenshots are rendered offscreen from the current code, using
demo sessions built from the synthetic fixture through the real code
paths (transcription, diarization, speaker learning, search indexing).
The README shows the three main shots; the rest live here.

![Main window — light theme (default), Record view](../screenshots/main-window.png)
*Record view, light theme (the default) — app picker with empty-picker guidance and a Refresh button, capture-mode callout, live level meters with their legend, Record/Pause/Stop, the Bookmark button on its own row below the transport buttons, the Dictation toggle beside Record, and the live transcript beside it, with the plain "Draft transcription" line.*

![Recording in progress](../screenshots/recording-in-progress.png)
*Mid-recording — red status pill, running timer, live meters,
Pause/Stop enabled, the Bookmark button on its own row below the
transport buttons, and the first draft lines landing in the live transcript
as the meeting runs, grey and italic.*

![Schedules page](../screenshots/schedules-view.png)
*Schedules page — the schedule list with status per schedule, and the form (date/time, app, subject) with Schedule and Cancel selected. The empty state reads "No recordings scheduled".*

![Settings view — Dark mode](../screenshots/settings-view-dark.png)
*Settings view — the Dark mode checkbox at the top of the page (Appearance), above the transcription and retention settings.*

![Main window — light theme](../screenshots/main-window-light.png)
*Record view, light theme — the true light-theme render of the
Record screen (empty-picker guidance, meter legend, Dictation
explained, plain "Draft transcription" line).*

![Main window — dark theme](../screenshots/main-window-dark.png)
*Same Record view, dark theme.*

![Library view](../screenshots/library-view.png)
*Library — recording list, starred recordings first, grouped under week
headers ("This week", "Week of …"), search with the Hybrid /
Text / Semantic mode picker, the source filter and the speaker
filter. Each row shows the recording title and date, then duration,
speakers and source. Star, Rename, Delete and Open act on the
selected row; the disk line is in the footer.
(The calendar has its own Calendar page now.)*

![Calendar view](../screenshots/calendar-view.png)
*Calendar — November 2026 with the Nov 7 demo recording's badge
(time and app). Month | Work week | Day switches the view;
click a badge to open that recording; ‹ / › step one period at a
time, Today jumps back to the current period. The speaker filter
above the grid dims days with no matching recording.*

![Session view](../screenshots/session-view.png)
*Session view — the open recording's transcript (Original (as
spoken) / Cleaned up / Cleaned up with cloud AI version list,
Clean up transcript, Polish with on-device AI, Clean up with
cloud AI), the waveform timeline with its legend, speaker
colours and bookmark markers, the bookmark list, and the
speaker suggestions for this recording in plain words, with
their status line.*

![People view](../screenshots/people-view.png)
*People — known speakers learned in earlier calls (John, Priya,
Marcus in the demo). Select a speaker to Play sample, Rename, or
Open person page; Rename opens the rename panel on the Session
view. A person page lists that speaker's meetings and utterances
with click-to-play, plus their voice sample.*

![Person page](../screenshots/person-page.png)
*Person page — John's meetings with utterance counts, everything
he said (click to play), and his voice sample, with Rename.*

![Settings view](../screenshots/settings-view.png)
*Settings view, scrolled to the top — "Recording devices"
(microphone / system audio, Refresh devices) at the top, then the
"Pre-roll & enterprise cleanup" section with the pre-roll consent
note, the enterprise-cleanup opt-in, and the tinyfix checkbox,
unchecked (off by default; mode "careful"), and the disk line, with
Save settings / Discard changes at the bottom. The rest of the
Settings form (output folder, capture mode, source, models) lives
further down the same scroll area.*

![MCP setup view](../screenshots/mcp-setup-view.png)
*MCP setup view, scrolled to the bottom of the page — the "Copy
Codex config" button, the on-demand status check (all four checks
green: tools module imports, SDK installed, recordings folder
found, sessions exposed), and the thirteen-tool list in plain
language, with the scheduling exception stated ("read-only, except
the four scheduling tools"). The top of the page (above the fold)
holds the run command and the copy-paste configs for Claude Code,
Claude Desktop, and Codex.*

![Help view](../screenshots/help-view.png)
*Help view — section list on the left, the repo docs rendered on the
right (Getting started shown).*

![Search window](../screenshots/browser-all.png)
*Search window — all recordings, newest first, each with a human status line. Select one and click "Open in main window" (or double-click it) to load it into the main window.*

![Semantic search](../screenshots/browser-search-december.png)
*Search: "December" finds the deadline discussion.*

![Exact-words search](../screenshots/browser-search-budget.png)
*Exact-words search: "budget" finds the session — the word appears in the transcript ("the budget for the pilot is $12,000").*

Rendered offscreen on Linux from the demo sessions, so the device
dropdowns show "(no microphone found)" — the render machine has no
audio hardware. On a real machine they list your mic and loopback
devices.
