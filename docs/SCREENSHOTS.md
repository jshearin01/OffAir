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
*Schedules page — the schedule list with status per schedule and Cancel selected / Delete directly below the list, above the "Schedule a recording" form (date/time, app, subject). The empty state reads "No recordings scheduled".*

![Settings view — Dark mode](../screenshots/settings-view-dark.png)
*Settings view — the Dark mode checkbox at the top of the page (Appearance), above the recording devices, pre-roll & enterprise cleanup, and retention settings.*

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
speakers and source. Right-click or use the footer buttons to Star,
Rename, Delete, or Open; the disk line is in the footer.*

![Calendar view](../screenshots/calendar-view.png)
*Calendar — Month view with Today highlighted and one badge per
recording (time, title, and source). Month | Work week | Day switches
the view; click a badge to open that recording; ‹ / › step one period
at a time, Today jumps back to the current period. The speaker filter
above the grid dims days with no matching recording.*

![Session view — light theme](../screenshots/session-view.png)
*Session view (light) — the open recording's transcript with Copy
transcript and Stop playback controls, Original (as spoken) / Cleaned
up / Cleaned up with cloud AI version list, Clean up / Polish / Cloud
AI buttons on a second row without clipping, the streaming waveform
with speaker colours and red bookmark ticks, and the bookmark list
(with Add and Delete).*

![Session view — dark theme](../screenshots/session-view-dark.png)
*Session view (dark) — same view using dark-mode-safe pastel speaker
colours across both the waveform and transcript segments.*

![People view](../screenshots/people-view.png)
*People — known speakers learned in earlier calls (John, Priya,
Marcus in the demo). Select a speaker to Play sample, Rename, or
Open person page.*

![Person page](../screenshots/person-page.png)
*Person page — John's meetings with titles and utterance counts,
everything he said (click to play), and his voice sample, with Rename.*

![Settings view](../screenshots/settings-view.png)
*Settings view, scrolled to the top — Appearance (Dark mode),
Recording devices (microphone / system audio, Refresh devices), and
Pre-roll & enterprise cleanup, with Save settings / Discard changes
at the bottom. The rest of the Settings form (output folder, capture
mode, source, models) lives further down the same scroll area.*

![MCP setup view](../screenshots/mcp-setup-view.png)
*MCP setup view — the run command, copy-paste configs for Claude
Code, Claude Desktop, and Codex, the on-demand status check, and the
thirteen-tool list in plain language.*

![Help view — light theme](../screenshots/help-view.png)
*Help view (light) — section list on the left, the repo docs rendered
on the right (Getting started shown).*

![Help view — dark theme](../screenshots/help-view-dark.png)
*Help view (dark) — same documentation pane with high-contrast links.*

![Search window](../screenshots/browser-all.png)
*Search window — all recordings, newest first, each with a single star
when pinned and a human status line. Select one and click "Open in
main window" (or double-click it) to load it into the Session view.*

![Search — "December"](../screenshots/browser-search-december.png)
*Search: "December" finds the deadline discussion and highlights the
match in the transcript preview.*

![Exact-words search — "budget"](../screenshots/browser-search-budget.png)
*Exact-words search: "budget" finds the session and highlights "budget"
in the transcript ("The budget for the pilot is $12,000").*

Rendered offscreen on Linux from the demo sessions, so the device
dropdowns show "(no microphone found)" — the render machine has no
audio hardware. On a real machine they list your mic and loopback
devices.
