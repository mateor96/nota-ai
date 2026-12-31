    const dropZone      = document.getElementById('drop-zone');
    const fileInput     = document.getElementById('file-input');
    const transcribeBtn = document.getElementById('transcribe-btn');
    const progressSec   = document.getElementById('progress-section');
    const jobsListEl    = document.getElementById('jobs-list');
    const noticesEl     = document.getElementById('notices');
    const resultSec     = document.getElementById('result-section');
    const audioPlayer   = document.getElementById('audio-player');
    const transcriptEl  = document.getElementById('transcript');
    const legendEl      = document.getElementById('speaker-legend');

    let selectedFile    = null;
    // The archive entry shown in the result section, or null when none is.
    // A finished job IS the archive entry with the same id, so there is no
    // separate "live result" state.
    //
    // Anything that outlives the click that started it (a debounced save, a
    // fetch, a stream) must NOT read this when it finally runs: by then the
    // user may be looking at another entry, and the write would land there.
    // Such code captures the id it was started for.
    let currentEntryId  = null;
    // viewSeq changes whenever the result section shows something else (or is
    // hidden); a continuation compares it with the value it started with to
    // learn whether "its" entry is still on screen. openSeq numbers requests
    // to open an entry, so that only the latest one is allowed to render.
    let viewSeq         = 0;
    let openSeq         = 0;
    let opensInFlight   = 0;
    // 'transcribe' (the New tab), 'archive' (the list), or 'entry' (an entry
    // opened from the list or from a notice, with no tab active).
    let currentTab      = 'transcribe';
    let speakerNames    = {};     // { SPEAKER_00: "Alice", … }
    let currentFilename = null;

    const SPEAKER_COLORS = ['s0','s1','s2','s3','s4'];
    const JSON_HEADERS   = { 'Content-Type': 'application/json' };

    function displayName(id) {
      return speakerNames[id] || id.replace('SPEAKER_', 'Speaker ');
    }

    // ── Notices ───────────────────────────────────────────────────────────────
    // Messages about something that happened away from where the user is
    // looking: a transcript became ready while another one is open, a save
    // failed. They stay until dismissed. A notice with a `key` replaces the
    // previous one with that key.

    function showNotice(text, { kind = 'info', key = null, actionLabel = null, onAction = null } = {}) {
      if (key) dismissNotice(key);
      const el = document.createElement('div');
      el.className = `notice ${kind}`;
      if (key) el.dataset.key = key;
      const msg = document.createElement('span');
      msg.className = 'notice-text';
      msg.textContent = text;
      el.appendChild(msg);
      if (actionLabel) {
        const act = document.createElement('button');
        act.type = 'button';
        act.className = 'notice-action';
        act.textContent = actionLabel;
        act.addEventListener('click', () => { el.remove(); onAction(); });
        el.appendChild(act);
      }
      const close = document.createElement('button');
      close.type = 'button';
      close.className = 'notice-close';
      close.title = 'Dismiss';
      close.textContent = '✕';
      close.addEventListener('click', () => el.remove());
      el.appendChild(close);
      noticesEl.appendChild(el);
    }

    function dismissNotice(key) {
      noticesEl.querySelectorAll('.notice').forEach(el => { if (el.dataset.key === key) el.remove(); });
    }

    // ── Upload ────────────────────────────────────────────────────────────────

    const DROP_ZONE_IDLE = dropZone.innerHTML;

    dropZone.addEventListener('click', () => fileInput.click());
    fileInput.addEventListener('change', () => setFile(fileInput.files[0]));
    dropZone.addEventListener('dragover', e => { e.preventDefault(); dropZone.classList.add('drag-over'); });
    dropZone.addEventListener('dragleave', () => dropZone.classList.remove('drag-over'));
    dropZone.addEventListener('drop', e => {
      e.preventDefault();
      dropZone.classList.remove('drag-over');
      setFile(e.dataTransfer.files[0]);
    });

    function setFile(file) {
      if (!file) return;
      selectedFile = file;
      dropZone.classList.add('has-file');
      dropZone.innerHTML = `<strong>${escapeHtml(file.name)}</strong><small>${(file.size / 1e6).toFixed(1)} MB</small>`;
      transcribeBtn.disabled = false;
    }

    function clearFile() {
      selectedFile = null;
      fileInput.value = '';   // so that choosing the same file again fires 'change'
      dropZone.classList.remove('has-file');
      dropZone.innerHTML = DROP_ZONE_IDLE;
      transcribeBtn.disabled = true;
    }

    transcribeBtn.addEventListener('click', async () => {
      const file = selectedFile;
      if (!file) return;
      transcribeBtn.disabled = true;
      const jobId = await startUpload(file, {
        minSpeakers: document.getElementById('min-speakers').value,
        maxSpeakers: document.getElementById('max-speakers').value,
      });
      // Another file may have been chosen while this one was uploading; the
      // drop zone and the button then belong to that one.
      if (selectedFile !== file) return;
      if (jobId) clearFile();              // handed over: its row shows the rest
      else transcribeBtn.disabled = false; // refused: the row says why, let the user retry
    });

    let _uploadSeq = 0;

    // Send one file to the server and follow the job it becomes. Resolves to
    // the job id once the server has accepted the upload, or to null when it
    // has not - the job's row then says why.
    async function startUpload(file, { minSpeakers = '', maxSpeakers = '', failureHint = '' } = {}) {
      const params = new URLSearchParams();
      if (minSpeakers) params.set('min_speakers', minSpeakers);
      if (maxSpeakers) params.set('max_speakers', maxSpeakers);
      const form = new FormData();
      form.append('file', file);

      // The row exists before the server has given the job an id; until then
      // it goes by a local placeholder id.
      const job = addJob({ id: `upload-${++_uploadSeq}`, filename: file.name, state: 'uploading' });
      const refuse = reason => {
        failJob(job, `Upload failed: ${reason}${failureHint ? ' ' + failureHint : ''}`);
        return null;
      };

      let res, data = null;
      try {
        res = await fetch(`/transcribe?${params}`, { method: 'POST', body: form });
      } catch (e) {
        return refuse('the server could not be reached.');
      }
      try { data = await res.json(); } catch (e) { /* an error page, not JSON */ }
      if (!res.ok || !data || !data.job_id) {
        const said = data && (typeof data.error === 'string' ? data.error
                            : typeof data.detail === 'string' ? data.detail : '');
        return refuse(`${said || 'the server refused the file'} (HTTP ${res.status}).`);
      }

      if (jobs.has(data.job_id)) {
        // syncJobs() saw the new job in GET /jobs before this answer came in
        // and already made its row.
        removeJob(job);
        return data.job_id;
      }
      jobs.delete(job.id);
      job.id = data.job_id;
      jobs.set(job.id, job);
      job.state = 'running';
      trackJob(job);
      renderJob(job);
      followJob(job);
      return job.id;
    }

    // ── Jobs ──────────────────────────────────────────────────────────────────
    // Every transcription job this page knows about has its own row: several
    // can run at once, a reloaded page finds its jobs again through GET /jobs,
    // and a job that finishes while another transcript is open announces
    // itself instead of taking over the screen.
    //
    // job.state:  uploading → running → done | error
    //                                 ↘ lost   (the server no longer knows the job)

    const jobs = new Map();   // id → job, in the order the rows are shown

    // Shown in turn while the server reports "Transcribing..." so the long
    // wait has something to look at. Phrases are all honest descriptions of
    // what Whisper is actually doing.
    const TRANSCRIBE_PHRASES = [
      'Transcribing…',
      'Listening to audio…',
      'Decoding speech…',
      'Aligning word timestamps…',
      'Processing audio frames…',
      'Refining segments…',
    ];
    const PHRASE_MS = 5000;
    let _phraseTimer = null;

    const isActive       = job => job.state === 'uploading' || job.state === 'running';
    const isTranscribing = job => job.state === 'running' && !job.offline && job.transcribingSince != null;

    function addJob(fields) {
      const job = {
        pct: 0, message: '', detail: '', hasResult: false,
        offline: false,            // the progress stream broke and is being re-established
        transcribingSince: null,
        es: null, retryTimer: null, retries: 0,
        ...fields,
      };
      const el = document.createElement('div');
      el.className = 'job';
      el.innerHTML = `
        <div class="job-head">
          <span class="job-name"></span>
          <button class="dl-btn job-open" type="button">Open</button>
          <button class="job-dismiss" type="button" title="Dismiss">✕</button>
        </div>
        <div class="progress-track"><div class="progress-fill"></div></div>
        <div class="stage-row">
          <span class="stage-spinner"></span>
          <span class="stage-label"></span>
          <span class="stage-pct"></span>
        </div>
        <div class="job-detail"></div>`;
      el.querySelector('.job-open').addEventListener('click', () => openJobResult(job));
      el.querySelector('.job-dismiss').addEventListener('click', () => dismissJob(job));
      job.el = el;
      jobs.set(job.id, job);
      jobsListEl.appendChild(el);
      renderJob(job);
      return job;
    }

    function jobLabel(job) {
      if (job.state === 'uploading') return 'Uploading…';
      if (job.state === 'done')      return 'Ready';
      if (job.state === 'error')     return 'Failed';
      if (job.state === 'lost')      return job.lostLabel || 'Not finished';
      if (job.offline)               return 'Connection lost — reconnecting…';
      if (job.transcribingSince != null) {
        const i = Math.floor((Date.now() - job.transcribingSince) / PHRASE_MS);
        return TRANSCRIBE_PHRASES[i % TRANSCRIBE_PHRASES.length];
      }
      return job.message || 'Starting…';
    }

    function renderJob(job) {
      const el = job.el;
      el.dataset.id    = job.id;
      el.dataset.state = job.state;
      el.querySelector('.job-name').textContent = job.filename;
      el.querySelector('.progress-fill').style.width = `${job.state === 'done' ? 100 : job.pct || 0}%`;
      el.querySelector('.stage-spinner').classList.toggle('is-hidden', !isActive(job));
      el.querySelector('.stage-label').textContent = jobLabel(job);
      el.querySelector('.stage-pct').textContent =
        job.state === 'running' && !job.offline ? `${Math.round(job.pct || 0)}%` : '';
      el.querySelector('.job-open').style.display    = job.state === 'done' ? '' : 'none';
      el.querySelector('.job-dismiss').style.display = isActive(job) ? 'none' : '';

      const detail = el.querySelector('.job-detail');
      detail.textContent = job.detail || '';
      if (job.state === 'error' && job.hasResult) {
        // The transcript exists but is not in the archive (yet): the only way
        // to get at it from here is the job's own result.
        detail.append(' Download the transcript: ');
        [['txt', 'TXT'], ['md', 'Markdown'], ['json', 'JSON']].forEach(([fmt, label], i) => {
          if (i) detail.append(' · ');
          const a = document.createElement('a');
          a.href = `/result/${job.id}/${fmt}`;
          a.download = `transcript.${fmt}`;
          a.textContent = label;
          detail.appendChild(a);
        });
      }
      refreshJobsUi();
    }

    // The parts of the page that depend on the set of jobs as a whole.
    function refreshJobsUi() {
      progressSec.style.display = currentTab === 'transcribe' && jobs.size ? 'block' : 'none';
      const badge = document.getElementById('jobs-badge');
      badge.textContent = jobs.size ? String(jobs.size) : '';
      const any = [...jobs.values()].some(isTranscribing);
      if (any && !_phraseTimer) {
        _phraseTimer = setInterval(() => jobs.forEach(j => { if (isTranscribing(j)) renderJob(j); }), 1000);
      } else if (!any && _phraseTimer) {
        clearInterval(_phraseTimer);
        _phraseTimer = null;
      }
    }

    function removeJob(job) {
      stopFollowing(job);
      if (jobs.get(job.id) === job) jobs.delete(job.id);
      job.el.remove();
      dismissNotice(`job-${job.id}`);
      refreshJobsUi();
    }

    // The jobs this browser is waiting for: started here, or seen running
    // here, and not yet opened or dismissed. Remembered across reloads so
    // that a job which ended while no page was open is still reported - also
    // when the server has been restarted since and no longer lists it. Ids
    // and file names only, in this browser's own storage for this origin.
    const TRACKED_KEY = 'nota.jobs.tracked';   // { id: filename }

    function readTracked() {
      try {
        const stored = JSON.parse(localStorage.getItem(TRACKED_KEY));
        return stored && typeof stored === 'object' && !Array.isArray(stored) ? stored : {};
      } catch (e) {
        return {};
      }
    }
    function writeTracked(tracked) {
      // Storage may be unavailable (private window, quota). Running jobs are
      // then still found through GET /jobs; only finished ones go unreported.
      try { localStorage.setItem(TRACKED_KEY, JSON.stringify(tracked)); } catch (e) { /* see above */ }
    }
    function trackJob(job) {
      job.tracked = true;
      const tracked = readTracked();
      tracked[job.id] = job.filename;
      writeTracked(tracked);
    }
    function settleJob(id) {
      const tracked = readTracked();
      delete tracked[id];
      writeTracked(tracked);
    }

    function dismissJob(job) {
      if (job.tracked) settleJob(job.id);   // a refused upload never got a server id
      removeJob(job);
    }

    async function fetchJobs() {
      const res = await fetch('/jobs');
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      return (await res.json()).jobs;
    }

    // Bring the rows in line with the server: called on load and whenever the
    // New tab is shown. Picks up jobs this page does not know (started before
    // a reload, or in another tab) and finds out what became of jobs this
    // browser was waiting for that the server no longer lists.
    let _syncing = false;
    async function syncJobs() {
      if (_syncing) return;
      _syncing = true;
      try {
        let listed;
        try { listed = await fetchJobs(); } catch (e) { return; }
        const listedIds = new Set(listed.map(j => j.id));
        const tracked = readTracked();

        for (const snap of listed) {
          if (jobs.has(snap.id)) continue;   // already followed by its own stream
          // The server lists finished jobs for an hour. Only the ones this
          // browser was waiting for are news here; the rest were opened or
          // dismissed already, or belong to another browser.
          const finished = snap.status === 'done' || snap.status === 'error';
          if (finished && !(snap.id in tracked)) continue;
          const job = addJob({ id: snap.id, filename: snap.filename, state: 'running' });
          trackJob(job);
          applySnapshot(job, snap, { quiet: true });
        }

        // A job given up as lost may have reached the archive since.
        for (const job of jobs.values()) {
          if (job.state === 'lost' && !job.lostLabel) recheckLostJob(job);
        }

        for (const [id, filename] of Object.entries(tracked)) {
          if (listedIds.has(id) || jobs.has(id)) continue;
          const job = addJob({ id, filename, state: 'running', message: 'Checking…', tracked: true });
          resolveUnknownJob(job, { quiet: true });
        }
      } finally {
        _syncing = false;
      }
    }

    // `quiet` is for a state that is merely being discovered (page load): the
    // row shows it, but nothing opens by itself and no notice pops up.
    function applySnapshot(job, snap, { quiet = false } = {}) {
      if (snap.pct != null) job.pct = snap.pct;
      if (snap.status === 'done') {
        const warning = snap.audio_kept_at
          ? `The audio could not be stored in the archive. It was kept at ${snap.audio_kept_at}.` : '';
        return finishJob(job, { warning, quiet });
      }
      if (snap.status === 'error') {
        return failJob(job, snap.error || snap.message, { hasResult: snap.has_result, quiet });
      }
      job.offline = false;
      setJobMessage(job, snap.message);
      renderJob(job);
      // job.retries is left alone: only an event that really arrives over
      // the stream resets the back-off.
      if (!job.es) followJob(job);
    }

    function setJobMessage(job, message) {
      job.message = message || job.message;
      if ((job.message || '').startsWith('Transcribing')) {
        if (job.transcribingSince == null) job.transcribingSince = Date.now();
      } else {
        job.transcribingSince = null;
      }
    }

    function stopFollowing(job) {
      if (job.es) { job.es.close(); job.es = null; }
      clearTimeout(job.retryTimer);
      job.retryTimer = null;
    }

    function followJob(job) {
      stopFollowing(job);
      const es = new EventSource(`/progress/${job.id}`);
      job.es = es;
      es.onmessage = e => {
        if (job.es !== es) return;   // a stream that was already replaced
        const data = JSON.parse(e.data);
        job.offline = false;
        job.retries = 0;
        if (data.pct != null) job.pct = data.pct;
        if (data.stage === 'done')  return finishJob(job, { warning: data.warning });
        if (data.stage === 'error') {
          failJob(job, data.message);
          // Whether a transcript can still be downloaded is part of the job's
          // snapshot, not of the event.
          fetchJobs().then(list => {
            const snap = list.find(j => j.id === job.id);
            if (snap && snap.has_result && job.state === 'error') { job.hasResult = true; renderJob(job); }
          }).catch(() => {});
          return;
        }
        setJobMessage(job, data.message);
        renderJob(job);
      };
      es.onerror = () => {
        if (job.es !== es) return;
        // Left alone, EventSource reconnects by itself - but blindly: it
        // cannot tell "the connection dropped" from "there is no such job any
        // more" (a 404 simply ends it, and the row would spin forever). So
        // take over: close it, and ask the server what became of the job.
        stopFollowing(job);
        job.offline = true;
        renderJob(job);
        scheduleJobCheck(job);
      };
    }

    function scheduleJobCheck(job) {
      // 0.5 s, 1 s, 2 s, 4 s, then every 5 s for as long as the page is open:
      // a restarting server comes back after seconds, a stopped one after
      // however long the user takes to start it.
      const delay = Math.min(5000, 500 * 2 ** job.retries++);
      clearTimeout(job.retryTimer);
      job.retryTimer = setTimeout(() => checkJob(job), delay);
    }

    const stillWaitingFor = job => jobs.get(job.id) === job && job.state === 'running';

    // Decide what became of a job whose progress stream broke.
    async function checkJob(job) {
      job.retryTimer = null;
      let listed;
      try {
        listed = await fetchJobs();
      } catch (e) {
        // The server is not answering at all: transient as far as anyone can
        // tell from here. Keep asking.
        if (stillWaitingFor(job)) scheduleJobCheck(job);
        return;
      }
      if (!stillWaitingFor(job)) return;
      const snap = listed.find(j => j.id === job.id);
      if (snap) applySnapshot(job, snap);   // still known: resume, or take its final state
      else await resolveUnknownJob(job);
    }

    // The server answers but has no such job: it was restarted (jobs live in
    // its memory) or the job finished long ago. A finished job is in the
    // archive under the same id; anything else never finished.
    async function resolveUnknownJob(job, { quiet = false } = {}) {
      let res;
      try { res = await fetch(`/archive/${job.id}`); } catch (e) { res = null; }
      if (!stillWaitingFor(job)) return;
      if (res && res.ok) return finishJob(job, { quiet });
      if (!res || res.status !== 404) return scheduleJobCheck(job);   // could not find out; ask again

      stopFollowing(job);
      job.state  = 'lost';
      job.detail = 'The server no longer knows this job: it was restarted before the transcription '
                 + 'finished, and nothing has reached the archive. The uploaded audio was kept in '
                 + '~/.transcribe/failed/ - upload it again from there, or the original file.';
      renderJob(job);
      if (!quiet && currentTab !== 'transcribe') {
        showNotice(`“${job.filename}” was not finished.`, { kind: 'error', key: `job-${job.id}` });
      }
      // Not necessarily the last word: a server that is stopped politely
      // finishes its running jobs before it exits, even after its successor
      // has taken over the port, and the transcript then turns up in the
      // archive after all. Keep an eye out for it for a while.
      job.lostChecks = 0;
      job.retryTimer = setTimeout(() => recheckLostJob(job), LOST_RECHECK_MS);
    }

    const LOST_RECHECK_MS  = 20000;
    const LOST_RECHECK_MAX = 45;     // 15 minutes

    async function recheckLostJob(job) {
      clearTimeout(job.retryTimer);
      job.retryTimer = null;
      let res = null;
      try { res = await fetch(`/archive/${job.id}`); } catch (e) { /* try again later */ }
      if (jobs.get(job.id) !== job || job.state !== 'lost' || job.lostLabel) return;
      if (res && res.ok) return finishJob(job);
      if (++job.lostChecks < LOST_RECHECK_MAX) {
        job.retryTimer = setTimeout(() => recheckLostJob(job), LOST_RECHECK_MS);
      }
    }

    function failJob(job, message, { hasResult = false, quiet = false } = {}) {
      stopFollowing(job);
      job.state     = 'error';
      job.offline   = false;
      job.detail    = message || 'Unknown error';
      job.hasResult = !!hasResult;
      renderJob(job);
      if (!quiet && currentTab !== 'transcribe') {
        showNotice(`“${job.filename}” failed.`, { kind: 'error', key: `job-${job.id}` });
      }
    }

    function finishJob(job, { warning = '', quiet = false } = {}) {
      stopFollowing(job);
      job.state   = 'done';
      job.offline = false;
      job.pct     = 100;
      job.detail  = warning || '';
      renderJob(job);
      if (quiet) return;
      // Show the transcript right away only if that cannot disturb anything:
      // the user is on the New tab, no other transcript is open or being
      // opened, and no recording is running. Otherwise say that it is ready
      // and leave the screen alone.
      const free = currentTab === 'transcribe' && currentEntryId === null
                && opensInFlight === 0 && !isRecording;
      if (free) {
        openJobResult(job);
      } else {
        showNotice(`“${job.filename}” is ready.`, {
          key: `job-${job.id}`, actionLabel: 'Open', onAction: () => openJobResult(job),
        });
      }
    }

    async function openJobResult(job) {
      // On success openEntry() retires the row (see settleShownJob).
      if (await openEntry(job.id) !== 'missing') return;
      job.state     = 'lost';
      job.lostLabel = 'No longer available';
      job.detail    = 'This transcript is no longer in the archive.';
      renderJob(job);
    }

    // The transcript of a finished job is on screen - by its row, its notice
    // or the archive list - so the job needs no further announcing.
    function settleShownJob(id) {
      const job = jobs.get(id);
      if (!job || job.state !== 'done') return;
      settleJob(id);
      dismissNotice(`job-${id}`);
      // The row has done its work, unless it carries a warning the user
      // should still be able to read.
      if (!job.detail) removeJob(job);
    }

    function setResultTitle(name) {
      currentFilename = name;
      document.getElementById('result-title').textContent = name;
    }

    // ── Shared render ─────────────────────────────────────────────────────────

    function showSegments(segments, layout, savedNames = {}) {
      speakerNames = {};
      resetSummaryPanel();
      clearGlossaryHits();
      const seen = [];
      segments.forEach(s => { if (!seen.includes(s.speaker)) seen.push(s.speaker); });
      renderLegend(seen, savedNames);
      renderTranscript(segments, layout);
    }

    // A names save waits 600 ms for the typing to settle. The entry id and the
    // names are captured when the save is scheduled and sent as captured; the
    // timer never looks at what is on screen when it fires. Whatever changes
    // the view flushes the pending save first (flushPendingEdits).
    let _namesSave = null;   // { id, names, timer }

    function saveNamesDebounced() {
      if (!currentEntryId) return;
      if (_namesSave) clearTimeout(_namesSave.timer);
      _namesSave = {
        id:    currentEntryId,
        names: { ...speakerNames },
        timer: setTimeout(() => flushNamesSave(), 600),
      };
    }

    // Send the pending names save now. Resolves when the server has answered.
    // `keepalive` lets the request outlive the page (used while unloading).
    function flushNamesSave({ keepalive = false } = {}) {
      if (!_namesSave) return Promise.resolve();
      const { id, names, timer } = _namesSave;
      clearTimeout(timer);
      _namesSave = null;
      return fetch(`/archive/${id}/names`, {
        method: 'PATCH', headers: JSON_HEADERS, body: JSON.stringify(names), keepalive,
      }).then(res => {
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
      }).catch(e => {
        showNotice(`The speaker names could not be saved (${e.message}).`, { kind: 'error', key: 'names-save' });
      });
    }

    // Finish whatever the user was still editing on the entry on screen. Must
    // run before the result section is given to another entry or hidden.
    function flushPendingEdits(opts) {
      if (_titleEdit) _titleEdit.commit(opts);
      flushNamesSave(opts);
    }
    // Closing or reloading the tab within the 600 ms must not lose the edit.
    window.addEventListener('pagehide', () => flushPendingEdits({ keepalive: true }));

    function renderLegend(speakers, savedNames = {}) {
      // Merge saved names into speakerNames
      Object.assign(speakerNames, savedNames);

      legendEl.innerHTML = speakers.map(id => {
        // By the speaker's number, like the labels in the transcript (see
        // .SPEAKER_00 in style.css), not by who happens to speak first.
        const color = SPEAKER_COLORS[(parseInt(id.split('_')[1], 10) || 0) % SPEAKER_COLORS.length];
        return `<div class="speaker-chip">
          <div class="chip-dot ${color}"></div>
          <input class="chip-input" data-id="${id}" value="${escapeHtml(displayName(id))}" placeholder="Name…">
        </div>`;
      }).join('');

      legendEl.querySelectorAll('.chip-input').forEach(input => {
        input.addEventListener('input', () => {
          const val = input.value.trim();
          speakerNames[input.dataset.id] = val || null;
          // The name stands at the head of each of the speaker's blocks and
          // on each of their interjections inside someone else's.
          transcriptEl.querySelectorAll('.turn-speaker, .inline-speaker').forEach(el => {
            if (el.dataset.speaker === input.dataset.id) el.textContent = displayName(input.dataset.id);
          });
          // The summary refers to speakers by label, so it follows as well.
          if (_shownSummary) renderSummary(_shownSummary);
          saveNamesDebounced();
        });
        input.addEventListener('focus', () => input.select());
      });
    }

    // Flat, time-sorted index of every word span on screen. Built once per
    // render and consulted by an rAF loop with a binary search so karaoke
    // highlighting stays cheap on long transcripts (~6k words).
    let _wordIndex = [];
    let _activeWordIdx = -1;
    let _rafId = null;
    let _paragraphStarts = [];  // for ↑/↓ paragraph-hop

    // Highlight slightly *before* the word's actual start so the visual feels
    // in sync with what the ear hears (compensates for paint lag + human
    // reaction time). Karaoke apps universally do some version of this.
    const HIGHLIGHT_LEAD_MS = 80;

    // The transcript on screen, kept for Copy and PDF. `segments` are the
    // speaker turns as stored; `layout` is how the server lays them out for
    // reading (app/layout.py): blocks of one speaker, split into paragraphs,
    // each paragraph a list of runs. A run is words[from:to] of
    // segments[segment]; a run by someone other than the block's speaker is
    // a listener's interjection ("Mhm.") shown where it was said.
    let _shown = { segments: [], layout: [] };

    function clock(t) {
      const mins = Math.floor(t / 60).toString().padStart(2, '0');
      const secs = Math.floor(t % 60).toString().padStart(2, '0');
      return `${mins}:${secs}`;
    }

    function renderTranscript(segments, layout) {
      _shown = { segments, layout };
      const rows = [];
      layout.forEach(block => {
        const who = escapeHtml(block.speaker);
        block.paragraphs.forEach((para, k) => {
          // One row per paragraph. The speaker is named where the speaker
          // changes - on the first paragraph of a block - and every row has
          // its time, so a long turn can still be entered anywhere.
          const cls = (k ? ' same-speaker' : '') + (k + 1 < block.paragraphs.length ? ' has-more' : '');
          rows.push(`<div class="turn ${who}${cls}" data-start="${para.start}">
          <div class="turn-meta">
            ${k ? '' : `<div class="turn-speaker" data-speaker="${who}">${escapeHtml(displayName(block.speaker))}</div>`}
            <div class="turn-time">${clock(para.start)}</div>
          </div>
          <div class="turn-text">${para.runs.map((run, r) => renderRun(segments, block, run, r)).join('')}</div>
        </div>`);
        });
      });
      transcriptEl.innerHTML = rows.join('');

      // A recording without speech gives a transcript without turns - what
      // Whisper writes over noise is dropped where it can be told (see
      // app/transcribe.py). Say so; a blank space reads as "broken".
      if (!segments.length) {
        transcriptEl.innerHTML = '<div class="transcript-empty">No speech was recognised in this recording.</div>';
      }

      // A click on the meta column seeks to the start of that paragraph.
      transcriptEl.querySelectorAll('.turn-meta').forEach(el => {
        el.addEventListener('click', () => {
          const start = parseFloat(el.parentElement.dataset.start);
          audioPlayer.currentTime = start;
          playAudio();
        });
      });
      // Word-level click seeks to that word.
      transcriptEl.querySelectorAll('.w').forEach(el => {
        el.addEventListener('click', () => {
          audioPlayer.currentTime = parseFloat(el.dataset.start);
          playAudio();
        });
      });

      rebuildWordIndex();
      _paragraphStarts = layout.flatMap(block => block.paragraphs.map(para => para.start));
    }

    function runWords(segments, run) {
      const seg = segments[run.segment];
      return seg.words && seg.words.length ? seg.words.slice(run.from, run.to) : null;
    }

    function renderRun(segments, block, run, position) {
      const words = runWords(segments, run);
      // Legacy entries (or any segment without word timestamps) fall back to
      // the plain text — no karaoke, but the rest of the UI still works.
      const body = words
        ? words.map(renderWord).join('')
        : (position ? ' ' : '') + escapeHtml(segments[run.segment].text);
      if (run.speaker === block.speaker) return body;
      // Someone else's short interjection inside this speaker's paragraph:
      // in place, with its speaker. Its words are ordinary word spans, so
      // they seek and highlight like any other.
      const who = escapeHtml(run.speaker);
      return ` <span class="inline-turn ${who}"><span class="inline-speaker" data-speaker="${who}">${escapeHtml(displayName(run.speaker))}</span>${body}</span>`;
    }

    function renderWord(w) {
      // A word the glossary replaced carries what it replaced (see
      // app/glossary.py); show that it is not the recogniser's own.
      const was = Array.isArray(w.original)
        ? ` title="Replaced from the glossary. Originally: ${escapeHtml(w.original.map(o => o.word).join('').trim())}"`
        : '';
      return `<span class="w${was ? ' replaced' : ''}" data-start="${w.start}" data-end="${w.end}"${was}>${escapeHtml(w.word)}</span>`;
    }

    // A paragraph as plain text, for Copy and PDF. `inline(speakerId, text)`
    // says how an interjection is written.
    function paragraphText(segments, block, para, inline) {
      const parts = [];
      para.runs.forEach(run => {
        const words = runWords(segments, run);
        const text = (words ? words.map(w => w.word).join('') : (segments[run.segment].text || '')).trim();
        if (text) parts.push(run.speaker === block.speaker ? text : inline(run.speaker, text));
      });
      return parts.join(' ');
    }

    function rebuildWordIndex() {
      const els = transcriptEl.querySelectorAll('.w');
      _wordIndex = new Array(els.length);
      for (let i = 0; i < els.length; i++) {
        _wordIndex[i] = {
          start: parseFloat(els[i].dataset.start),
          end:   parseFloat(els[i].dataset.end),
          el:    els[i],
        };
      }
      _activeWordIdx = -1;
    }

    function findWordIdx(t) {
      // Largest i where _wordIndex[i].start <= t. Returns -1 if t is before
      // the first word.
      let lo = 0, hi = _wordIndex.length - 1, best = -1;
      while (lo <= hi) {
        const mid = (lo + hi) >> 1;
        if (_wordIndex[mid].start <= t) { best = mid; lo = mid + 1; }
        else hi = mid - 1;
      }
      return best;
    }

    // Don't auto-scroll the active word into view if the user is reading
    // somewhere else — yanking the page back is one of the worst sins of
    // synced-text players.
    let _lastUserScrollAt = 0;
    document.addEventListener('scroll', () => { _lastUserScrollAt = Date.now(); }, { passive: true });

    function syncKaraoke() {
      if (!_wordIndex.length || _durationProbe) return;
      const t = audioPlayer.currentTime + HIGHLIGHT_LEAD_MS / 1000;
      const idx = findWordIdx(t);
      if (idx === _activeWordIdx) return;

      // Forward: mark every word we just passed as 'is-spoken' so the reader
      // has a visible trail of where they've been. Backward (seek-back): unset
      // the trail past the new position.
      if (idx > _activeWordIdx) {
        for (let i = Math.max(0, _activeWordIdx); i < idx; i++) {
          _wordIndex[i].el.classList.add('is-spoken');
        }
      } else if (idx < _activeWordIdx) {
        for (let i = idx + 1; i <= _activeWordIdx && i < _wordIndex.length; i++) {
          if (i >= 0) _wordIndex[i].el.classList.remove('is-spoken');
        }
      }

      if (_activeWordIdx >= 0 && _activeWordIdx < _wordIndex.length) {
        _wordIndex[_activeWordIdx].el.classList.remove('is-active');
      }
      _activeWordIdx = idx;
      if (idx < 0) return;
      const el = _wordIndex[idx].el;
      el.classList.add('is-active');

      if (Date.now() - _lastUserScrollAt > 3000) {
        const rect = el.getBoundingClientRect();
        if (rect.top < 80 || rect.bottom > window.innerHeight - 40) {
          el.scrollIntoView({ behavior: 'smooth', block: 'center' });
        }
      }
    }

    function startKaraokeLoop() {
      if (_rafId != null) return;
      const tick = () => {
        syncKaraoke();
        if (audioPlayer.paused) { _rafId = null; return; }
        _rafId = requestAnimationFrame(tick);
      };
      _rafId = requestAnimationFrame(tick);
    }
    function stopKaraokeLoop() {
      if (_rafId != null) { cancelAnimationFrame(_rafId); _rafId = null; }
      syncKaraoke();  // one final sync after pause/seek so position is exact
    }
    audioPlayer.addEventListener('play',    startKaraokeLoop);
    audioPlayer.addEventListener('playing', startKaraokeLoop);
    audioPlayer.addEventListener('pause',   stopKaraokeLoop);
    audioPlayer.addEventListener('seeked',  syncKaraoke);

    // MediaRecorder writes WebM without a duration in the header - it cannot
    // know the length while it is still recording - so the player reports
    // Infinity for a recording made in the Record tab: no total time and no
    // usable seek bar. Seeking far past the end makes the browser read to the
    // real end, after which it announces the true duration; playback is then
    // put back to the start. _durationProbe is non-zero while that runs, and
    // keeps the karaoke highlight from following the detour.
    let _durationProbe = 0;
    let _probeSeq = 0;

    function endDurationProbe() {
      if (!_durationProbe) return;
      _durationProbe = 0;
      // Not if the user has already started playing from somewhere.
      if (audioPlayer.paused) audioPlayer.currentTime = 0;
    }
    audioPlayer.addEventListener('loadedmetadata', () => {
      _durationProbe = 0;
      if (audioPlayer.duration !== Infinity) return;
      const probe = _durationProbe = ++_probeSeq;
      audioPlayer.currentTime = 1e101;
      // A browser that never comes up with a duration must not leave the
      // player parked at the end.
      setTimeout(() => { if (_durationProbe === probe) endDurationProbe(); }, 3000);
    });
    audioPlayer.addEventListener('durationchange', () => {
      if (_durationProbe && audioPlayer.duration !== Infinity) endDurationProbe();
    });

    // play() rejects when the file is missing or a pause overtakes it. The
    // player shows that itself; there is nothing left to handle.
    function playAudio() {
      audioPlayer.play().catch(() => {});
    }

    async function dlFile(fmt) {
      // The entry and the names as they are at the click: by the time the
      // text has arrived, another entry (with other names) may be on screen.
      const id = currentEntryId;
      if (!id) return;
      const names = { ...speakerNames };
      try {
        const res = await fetch(`/archive/${id}/download/${fmt}`);
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        let text = await res.text();
        Object.entries(names).forEach(([id, name]) => {
          // A function: in a string, "$&" and the like would be expanded.
          if (name) text = text.replaceAll(id, () => name);
        });
        triggerDownload(new Blob([text], { type: 'text/plain' }), `transcript.${fmt}`);
      } catch (e) {
        alert('Download failed: ' + e.message);
      }
    }

    function copyTranscript() {
      const { segments, layout } = _shown;
      if (!layout.length) return;
      // "[Name 00:12]" heads a speaker's block; its paragraphs follow, one per
      // blank line. An interjection reads [Name: Mhm.] where it was said.
      const text = layout.map(block => {
        const paragraphs = block.paragraphs.map(para =>
          paragraphText(segments, block, para, (who, said) => `[${displayName(who)}: ${said}]`));
        return `[${displayName(block.speaker)} ${clock(block.start)}]\n${paragraphs.join('\n\n')}`;
      }).join('\n\n');
      navigator.clipboard.writeText(text).then(() => {
        const btn = document.getElementById('copy-btn');
        const prev = btn.innerHTML;
        btn.innerHTML = '<svg width="11" height="11" viewBox="0 0 11 11" fill="none"><path d="M1.5 6l3 3 5-5" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/></svg>Copied!';
        btn.style.color = 'var(--accent)';
        btn.style.borderColor = 'var(--accent)';
        setTimeout(() => { btn.innerHTML = prev; btn.style.color = ''; btn.style.borderColor = ''; }, 1800);
      });
    }

    function dlPDF() {
      if (!currentEntryId) return;
      const { segments, layout } = _shown;
      const rows = layout.map(block => block.paragraphs.map((para, k) => {
        const text = para.runs.map(run => {
          const words = runWords(segments, run);
          const said = escapeHtml((words ? words.map(w => w.word).join('') : (segments[run.segment].text || '')).trim());
          return run.speaker === block.speaker
            ? said
            : `<span class="ij">[<span class="spk-inline">${escapeHtml(displayName(run.speaker))}</span> ${said}]</span>`;
        }).join(' ');
        return `<div class="turn${k ? ' cont' : ''}">
          <div class="meta">${k ? '' : `<span class="spk">${escapeHtml(displayName(block.speaker))}</span>`}<span class="ts">${clock(para.start)}</span></div>
          <div class="txt">${text}</div>
        </div>`;
      }).join('')).join('');

      const summary = _shownSummary
        ? `<h1>${escapeHtml(_shownSummary.title || 'Summary')}</h1><div class="summary">${summaryHtml(_shownSummary, { seek: false })}</div>`
        : '';

      const win = window.open('', '_blank');
      win.document.write(`<!DOCTYPE html><html><head><title>Transcript</title>
<style>
  body { font-family: Georgia, serif; max-width: 640px; margin: 2.5cm auto; font-size: 11pt; line-height: 1.65; color: #2d2a26; }
  h1 { font-weight: normal; font-size: 1.3rem; margin-bottom: 2rem; border-bottom: 1px solid #ccc; padding-bottom: 0.75rem; }
  .turn { display: grid; grid-template-columns: 100px 1fr; gap: 1rem; padding: 0.7rem 0 0.35rem; border-top: 1px solid #f0ece4; break-inside: avoid; }
  .turn.cont { border-top: none; padding-top: 0.2rem; }
  .ij { color: #6b6257; }
  .spk-inline { font-size: 0.72rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.07em; }
  .meta { padding-top: 0.1rem; }
  .spk { display: block; font-size: 0.72rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.07em; }
  .ts  { display: block; font-size: 0.72rem; color: #9a8f82; font-family: monospace; margin-top: 0.1rem; }
  .txt { font-size: 0.97rem; }
  .summary { margin-bottom: 2.5rem; }
  .summary h3, .summary h4, .summary h5 { font-size: 1rem; margin: 1.2rem 0 0.4rem; break-after: avoid; }
  .summary ul, .summary ol { padding-left: 1.2rem; margin: 0; }
  .summary li { margin-bottom: 0.45rem; break-inside: avoid; }
  .summary-quote, .summary-note { font-size: 0.9rem; color: #6b6257; }
  .summary-time { font-family: monospace; font-size: 0.8rem; }
  @media print { body { margin: 1.5cm; } }
</style></head><body>
${summary}<h1>Transcript</h1>${rows}
<script>setTimeout(() => { window.print(); }, 400);<\/script>
</body></html>`);
      win.document.close();
    }

    function triggerDownload(blob, filename) {
      const url = URL.createObjectURL(blob);
      const a   = document.createElement('a');
      a.href    = url;
      a.download = filename;
      document.body.appendChild(a);
      a.click();
      document.body.removeChild(a);
      setTimeout(() => URL.revokeObjectURL(url), 1000);
    }

    // For text placed in markup, element content and quoted attribute values
    // alike. Quotes matter: a speaker name such as  Dr. "Q"  ends up in
    // value="…", and unescaped it cut the name short there and let the rest
    // of it in as attributes.
    function escapeHtml(s) {
      return String(s ?? '').replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;')
                      .replace(/"/g,'&quot;').replace(/'/g,'&#39;');
    }

    // ── Keyboard shortcuts ────────────────────────────────────────────────────

    function isTypingTarget(el) {
      if (!el) return false;
      const tag = el.tagName;
      return tag === 'INPUT' || tag === 'TEXTAREA' || el.isContentEditable;
    }

    function isResultVisible() {
      return resultSec && resultSec.style.display !== 'none';
    }

    function jumpToParagraph(delta) {
      if (!_paragraphStarts.length) return;
      const t = audioPlayer.currentTime;
      // Find the index of the current paragraph, then step.
      let cur = 0;
      for (let i = 0; i < _paragraphStarts.length; i++) {
        if (_paragraphStarts[i] <= t + 0.05) cur = i; else break;
      }
      const next = Math.max(0, Math.min(_paragraphStarts.length - 1, cur + delta));
      audioPlayer.currentTime = _paragraphStarts[next];
      playAudio();
    }

    document.addEventListener('keydown', (e) => {
      if (e.metaKey || e.ctrlKey || e.altKey) return;
      // Escape always works (to dismiss overlays) even from inside an input.
      if (e.key === 'Escape') { closeShortcutsOverlay(); closeGlossary(); return; }
      if (isTypingTarget(document.activeElement)) return;

      if (e.key === '?') { toggleShortcutsOverlay(); e.preventDefault(); return; }

      if (!isResultVisible() || !audioPlayer.src) return;

      switch (e.key) {
        case ' ':
        case 'k':
        case 'K':
          if (audioPlayer.paused) playAudio(); else audioPlayer.pause();
          e.preventDefault();
          break;
        case 'j':
        case 'J':
          audioPlayer.currentTime = Math.max(0, audioPlayer.currentTime - 5);
          e.preventDefault();
          break;
        case 'l':
        case 'L':
          audioPlayer.currentTime = Math.min(audioPlayer.duration || Infinity, audioPlayer.currentTime + 5);
          e.preventDefault();
          break;
        case 'ArrowLeft':
          audioPlayer.currentTime = Math.max(0, audioPlayer.currentTime - 2);
          e.preventDefault();
          break;
        case 'ArrowRight':
          audioPlayer.currentTime = Math.min(audioPlayer.duration || Infinity, audioPlayer.currentTime + 2);
          e.preventDefault();
          break;
        case 'ArrowUp':
          jumpToParagraph(-1);
          e.preventDefault();
          break;
        case 'ArrowDown':
          jumpToParagraph(1);
          e.preventDefault();
          break;
      }
    });

    function toggleShortcutsOverlay() {
      const el = document.getElementById('shortcuts-overlay');
      if (!el) return;
      el.style.display = el.style.display === 'flex' ? 'none' : 'flex';
    }
    function closeShortcutsOverlay() {
      const el = document.getElementById('shortcuts-overlay');
      if (el) el.style.display = 'none';
    }

    // ── Tabs ──────────────────────────────────────────────────────────────────

    function switchTab(tab) {
      closeEntry();
      currentTab = tab;
      document.querySelectorAll('.tab').forEach((el, i) => {
        el.classList.toggle('active', (i === 0) === (tab === 'transcribe'));
      });
      document.getElementById('archive-view').style.display   = tab === 'archive'    ? 'block' : 'none';
      document.getElementById('upload-section').style.display = tab === 'transcribe' ? 'block' : 'none';
      resultSec.style.display   = 'none';
      refreshJobsUi();   // the job rows belong to the New tab
      if (tab === 'archive') loadArchive();
      if (tab === 'transcribe') { syncJobs(); refreshRecoveryBox(); }
    }

    // The result section stops showing its entry: pending edits are sent
    // first, and everything still in flight for it is disowned.
    function closeEntry() {
      flushPendingEdits();
      openSeq++;
      viewSeq++;
      currentEntryId = null;
      audioPlayer.pause();   // its controls are about to be hidden
    }

    // ── Archive ───────────────────────────────────────────────────────────────

    let _archiveSeq = 0;

    async function loadArchive() {
      const q = (document.getElementById('archive-search')?.value || '').trim();
      const url = q ? `/archive/search?q=${encodeURIComponent(q)}` : '/archive';
      const seq = ++_archiveSeq;
      const entries = await fetch(url).then(r => r.json());
      if (seq !== _archiveSeq) return;   // a newer search has been sent; this answer is stale
      const el = document.getElementById('archive-list');
      if (!entries.length) {
        el.innerHTML = `<div class="archive-empty">${q ? 'No matches.' : 'No transcriptions yet.'}</div>`;
        return;
      }
      el.innerHTML = entries.map(e => renderArchiveEntry(e)).join('');
    }

    function renderArchiveEntry(e) {
      const date = new Date(e.created_at).toLocaleDateString('de-DE', { day:'2-digit', month:'short', year:'numeric' });
      const dur     = fmtDuration(e.duration_s);
      const spk     = e.speaker_count === 1 ? '1 speaker' : `${e.speaker_count} speakers`;
      const sumBadge = e.has_summary ? ' &middot; <span style="color:var(--accent)">✦</span>' : '';
      // snippet from FTS is pre-sanitized server-side except for the <mark> tags we asked for.
      const snippet = e.snippet ? `<div class="entry-snippet">${sanitizeSnippet(e.snippet)}</div>` : '';
      return `<div class="archive-entry" onclick="loadArchiveEntry('${e.id}')">
        <div style="min-width:0">
          <div class="entry-name">${escapeHtml(e.filename)}</div>
          <div class="entry-meta">${dur} &middot; ${spk}${sumBadge}</div>
          ${snippet}
        </div>
        <div class="entry-right">
          <div class="entry-date">${date}</div>
          <button class="entry-rename-btn" title="Rename" onclick="startArchiveRename(event,'${e.id}',this)"><svg width="10" height="10" viewBox="0 0 12 12" fill="none"><path d="M8.5 1.5a1.414 1.414 0 0 1 2 2L3.5 10.5 1 11l.5-2.5 7-7z" stroke="currentColor" stroke-width="1.3" stroke-linecap="round" stroke-linejoin="round"/></svg></button>
          <button class="entry-delete" title="Delete" onclick="deleteEntry(event,'${e.id}')">✕</button>
        </div>
      </div>`;
    }

    // Escape the snippet but preserve the <mark>...</mark> spans FTS5 inserts.
    function sanitizeSnippet(s) {
      return escapeHtml(s)
        .replaceAll('&lt;mark&gt;', '<mark>')
        .replaceAll('&lt;/mark&gt;', '</mark>');
    }

    let _searchDebounce = null;
    document.getElementById('archive-search')?.addEventListener('input', () => {
      clearTimeout(_searchDebounce);
      _searchDebounce = setTimeout(loadArchive, 180);
    });

    function loadArchiveEntry(id) {
      return openEntry(id);
    }

    // Show archive entry `id` in the result section. Resolves to 'shown',
    // 'missing' (no such entry), 'failed' (it could not be loaded) or
    // 'superseded' (the user went somewhere else before it arrived).
    async function openEntry(id) {
      const seq = ++openSeq;
      opensInFlight++;
      let res = null, entry = null;
      try {
        res = await fetch(`/archive/${id}`);
        if (res.ok) entry = await res.json();
      } catch (e) {
        /* reported below */
      } finally {
        opensInFlight--;
      }
      if (seq !== openSeq) return 'superseded';
      if (!entry) {
        const missing = !!res && res.status === 404;
        showNotice(missing ? 'That transcript is no longer in the archive.'
                           : 'The transcript could not be loaded - is the server running?',
                   { kind: 'error', key: 'open-entry' });
        return missing ? 'missing' : 'failed';
      }

      // Only now does the screen change hands: what was typed on the previous
      // entry up to this moment still belongs to that entry.
      flushPendingEdits();
      viewSeq++;
      currentEntryId = id;
      audioPlayer.src = entry.audio_ext ? `/archive/${id}/audio` : '';
      setResultTitle(entry.filename || '');
      showSegments(entry.segments, entry.layout, entry.speaker_names || {});
      if (currentTab !== 'transcribe') {
        // Opened from the archive list or from a notice: the entry takes the
        // page. On the New tab it appears below the upload form instead.
        document.getElementById('archive-view').style.display = 'none';
        document.querySelectorAll('.tab').forEach(el => el.classList.remove('active'));
        currentTab = 'entry';
      }
      resultSec.style.display = 'block';
      if (entry.summary) {
        document.getElementById('summary-section').style.display = 'block';
        renderSummary(entry.summary);
        document.getElementById('summarize-btn').textContent = '↻ Regenerate';
      }
      settleShownJob(id);
      loadGlossaryHits(id);
      return 'shown';
    }

    // #entry=<id> shows that transcript. The macOS call recorder opens this
    // address when a recording has been transcribed. The hash is removed so
    // that a reload does not bring back an entry the user has left since.
    function openLinkedEntry() {
      const id = new URLSearchParams(location.hash.slice(1)).get('entry');
      if (!id || !/^[\w-]+$/.test(id)) return;
      history.replaceState(null, '', location.pathname + location.search);
      openEntry(id);
    }

    async function deleteEntry(evt, id) {
      evt.stopPropagation();
      const entry = evt.target.closest('.archive-entry');
      const name  = entry?.querySelector('.entry-name')?.textContent?.trim() || 'this transcript';
      if (!confirm(`Delete "${name}"?\n\nThe transcript, summary, and audio file will be permanently removed.`)) return;
      await fetch(`/archive/${id}`, { method: 'DELETE' });
      // A job row or notice still offering this transcript would lead nowhere.
      const job = jobs.get(id);
      if (job) dismissJob(job);
      loadArchive();
    }

    function startArchiveRename(evt, id, btn) {
      evt.stopPropagation();
      const nameEl = btn.closest('.archive-entry').querySelector('.entry-name');
      const prev   = nameEl.textContent;
      const input  = document.createElement('input');
      input.className = 'rename-input';
      input.value = prev;
      nameEl.replaceWith(input);
      input.focus(); input.select();
      let committed = false;
      async function commit() {
        if (committed) return; committed = true;
        const val = input.value.trim() || prev;
        const newEl = document.createElement('div');
        newEl.className = 'entry-name'; newEl.textContent = val;
        input.replaceWith(newEl);
        await fetch(`/archive/${id}/rename`, {
          method: 'PATCH', headers: {'Content-Type':'application/json'},
          body: JSON.stringify({ filename: val })
        });
        if (currentEntryId === id) setResultTitle(val);
        renameJob(id, val);
      }
      input.addEventListener('blur', commit);
      input.addEventListener('keydown', e => {
        if (e.key === 'Enter') { e.preventDefault(); input.blur(); }
        if (e.key === 'Escape') { input.value = prev; input.blur(); }
      });
    }

    let _titleEdit = null;   // { commit } while the title is being edited

    function activateRenameTitle() {
      // The rename belongs to the entry on screen now, whatever is on screen
      // when it is committed.
      const id = currentEntryId;
      if (!id || _titleEdit) return;
      const span = document.getElementById('result-title');
      const prev = span.textContent;
      const input = document.createElement('input');
      input.className = 'rename-input';
      input.style.fontFamily = 'Georgia, serif';
      input.style.fontSize   = '1.05rem';
      input.value = prev;
      span.replaceWith(input);
      input.focus(); input.select();
      let committed = false;
      function commit({ keepalive = false } = {}) {
        if (committed) return; committed = true;
        _titleEdit = null;
        const val = input.value.trim() || prev;
        const newSpan = document.createElement('span');
        newSpan.id = 'result-title'; newSpan.className = 'result-title';
        newSpan.textContent = val;
        input.replaceWith(newSpan);
        if (val === prev) return;
        if (currentEntryId === id) currentFilename = val;
        fetch(`/archive/${id}/rename`, {
          method: 'PATCH', headers: JSON_HEADERS, body: JSON.stringify({ filename: val }), keepalive,
        }).then(res => {
          if (!res.ok) throw new Error(`HTTP ${res.status}`);
          renameJob(id, val);
        }).catch(e => {
          showNotice(`The new title could not be saved (${e.message}).`, { kind: 'error', key: 'title-save' });
          // Put the old title back - but only if that entry is still shown
          // and is not being renamed again.
          if (currentEntryId === id && !_titleEdit) setResultTitle(prev);
        });
      }
      _titleEdit = { commit };
      input.addEventListener('blur', () => commit());
      input.addEventListener('keydown', e => {
        if (e.key === 'Enter') { e.preventDefault(); input.blur(); }
        if (e.key === 'Escape') { input.value = prev; input.blur(); }
      });
    }

    // Keep a job row in step with the entry's new name.
    function renameJob(id, name) {
      const job = jobs.get(id);
      if (!job) return;
      job.filename = name;
      if (job.tracked) trackJob(job);
      renderJob(job);
    }

    function fmtDuration(s) {
      if (!s) return '—';
      const m = Math.floor(s / 60), sec = Math.floor(s % 60);
      return m > 0 ? `${m}m ${sec}s` : `${sec}s`;
    }

    // ── Input mode toggle ─────────────────────────────────────────────────────

    function switchInputMode(mode) {
      document.getElementById('mode-upload-btn').classList.toggle('active', mode === 'upload');
      document.getElementById('mode-record-btn').classList.toggle('active', mode === 'record');
      document.getElementById('upload-content').style.display  = mode === 'upload' ? 'block' : 'none';
      document.getElementById('record-content').style.display  = mode === 'record' ? 'block' : 'none';
      if (mode === 'record') populateDevices();
    }

    // ── Recording store ───────────────────────────────────────────────────────
    // A recording is written to IndexedDB chunk by chunk while it runs, so a
    // reload, a crash or a closed tab costs at most the last second instead
    // of the whole recording. The stored copy is deleted once the server has
    // accepted the upload: from then on the server keeps the audio, even if
    // the job fails (see ~/.transcribe/failed).
    //
    // Chunks are stored as ArrayBuffers under [recording id, sequence number];
    // joined in that order they are the same file MediaRecorder would have
    // handed over at the end.

    const recStore = (() => {
      const META = 'recordings', CHUNKS = 'chunks';
      let dbPromise = null;

      function open() {
        if (!dbPromise) {
          dbPromise = new Promise((resolve, reject) => {
            const req = indexedDB.open('nota-recordings', 1);
            req.onupgradeneeded = () => {
              req.result.createObjectStore(META, { keyPath: 'id' });
              req.result.createObjectStore(CHUNKS, { keyPath: ['rec', 'seq'] });
            };
            req.onsuccess = () => resolve(req.result);
            req.onerror   = () => reject(req.error);
          });
          dbPromise.catch(() => { dbPromise = null; });   // try again next time
        }
        return dbPromise;
      }

      // Run fn(meta store, chunk store) in one transaction; resolves once the
      // transaction has committed.
      async function run(mode, fn) {
        const db = await open();
        return new Promise((resolve, reject) => {
          // 'strict': report success only after the data has been flushed to
          // disk. One small write a second is cheap, and this is the only
          // copy of the recording.
          const tx = db.transaction([META, CHUNKS], mode, { durability: 'strict' });
          tx.oncomplete = () => resolve();
          tx.onerror = tx.onabort = () => reject(tx.error || new Error('IndexedDB transaction aborted'));
          fn(tx.objectStore(META), tx.objectStore(CHUNKS));
        });
      }

      const chunksOf = id => IDBKeyRange.bound([id, 0], [id, Number.MAX_SAFE_INTEGER]);

      return {
        putMeta(meta) {
          return run('readwrite', m => { m.put(meta); });
        },
        // The chunk and the totals that count it land in one transaction.
        append(meta, seq, data) {
          return run('readwrite', (m, c) => { c.put({ rec: meta.id, seq, data }); m.put(meta); });
        },
        async list() {
          let req;
          await run('readonly', m => { req = m.getAll(); });
          return req.result;
        },
        async blob(meta) {
          let req;
          await run('readonly', (m, c) => { req = c.getAll(chunksOf(meta.id)); });
          return new Blob(req.result.map(chunk => chunk.data), { type: meta.mimeType });
        },
        remove(id) {
          return run('readwrite', (m, c) => { m.delete(id); c.delete(chunksOf(id)); });
        },
      };
    })();

    // While a tab is recording, or uploading a recording, it holds a Web Lock
    // named after it. Another tab then knows not to offer that recording for
    // "recovery" - which would upload a partial copy and delete the rest
    // from under the tab still making it. The lock vanishes with its tab,
    // which is exactly when recovery should be offered.
    const recordingLockName = id => `nota-recording-${id}`;
    const busyRecordings = new Set();   // ids being recorded or uploaded in THIS tab

    function holdRecording(id) {
      busyRecordings.add(id);
      let unlock = () => {};
      if (navigator.locks) {
        const held = new Promise(resolve => { unlock = resolve; });
        navigator.locks.request(recordingLockName(id), () => held).catch(() => {});
      }
      return () => { busyRecordings.delete(id); unlock(); };
    }

    function recordingFile(blob, mimeType, when) {
      // What the recorder actually produced decides the extension - Chrome
      // records WebM, Safari records AAC in MP4 - because the server stores
      // and serves the file by it.
      const ext = mimeType.includes('mp4') ? 'm4a' : mimeType.includes('ogg') ? 'ogg' : 'webm';
      const ts  = new Date(when).toISOString().slice(0,16).replace('T','_').replaceAll(':','-');
      return new File([blob], `Recording_${ts}.${ext}`, { type: mimeType });
    }

    // Stored recordings nobody is working on: left behind by a tab that was
    // closed, reloaded or crashed mid-recording, or by an upload that failed.
    async function recoverableRecordings() {
      const metas = await recStore.list();
      const locked = navigator.locks && navigator.locks.query
        ? new Set(((await navigator.locks.query()).held || []).map(lock => lock.name))
        : null;
      const found = [];
      for (const meta of metas) {
        if (busyRecordings.has(meta.id)) continue;
        // Without Web Locks, a recording whose last chunk is seconds old is
        // taken to be still running in another tab.
        const busyElsewhere = locked
          ? locked.has(recordingLockName(meta.id))
          : !meta.stopped && Date.now() - meta.updatedAt < 10000;
        if (busyElsewhere) continue;
        if (!meta.chunks) {   // started, but nothing was captured
          recStore.remove(meta.id).catch(() => {});
          continue;
        }
        found.push(meta);
      }
      return found.sort((a, b) => a.startedAt - b.startedAt);
    }

    let _recoverySeq = 0;

    async function refreshRecoveryBox() {
      const box = document.getElementById('recovery-box');
      const seq = ++_recoverySeq;
      let metas = [];
      try {
        metas = await recoverableRecordings();
      } catch (e) {
        console.warn('recording store:', e);   // no IndexedDB: nothing to offer
      }
      if (seq !== _recoverySeq) return;   // a newer refresh is on its way
      box.innerHTML = '';
      box.style.display = metas.length ? 'block' : 'none';
      if (!metas.length) return;

      const head = document.createElement('div');
      head.className = 'recovery-head';
      head.textContent = metas.length === 1 ? 'Unsent recording' : 'Unsent recordings';
      const note = document.createElement('div');
      note.className = 'recovery-note';
      note.textContent = 'Saved in this browser, but not transcribed yet.';
      box.append(head, note);

      for (const meta of metas) {
        const row = document.createElement('div');
        row.className = 'recovery-item';
        const when = new Date(meta.startedAt).toLocaleString('de-DE', {
          day: '2-digit', month: 'short', year: 'numeric', hour: '2-digit', minute: '2-digit',
        });
        const info = document.createElement('span');
        info.className = 'recovery-info';
        const length = fmtDuration(Math.max(1, (meta.updatedAt - meta.startedAt) / 1000));
        info.textContent = `${when} · about ${length} · ${(meta.bytes / 1e6).toFixed(1)} MB`;
        row.appendChild(info);
        const actions = [
          ['rec-transcribe', 'Transcribe', () => transcribeRecovered(meta, row)],
          ['rec-save',       'Save file',  () => saveRecovered(meta)],
          ['rec-discard',    'Discard',    () => discardRecovered(meta)],
        ];
        for (const [cls, label, run] of actions) {
          const btn = document.createElement('button');
          btn.type = 'button';
          btn.className = `dl-btn ${cls}`;
          btn.textContent = label;
          btn.addEventListener('click', run);
          row.appendChild(btn);
        }
        box.appendChild(row);
      }
    }

    async function transcribeRecovered(meta, row) {
      if (busyRecordings.has(meta.id)) return;
      const release = holdRecording(meta.id);
      row.querySelectorAll('button').forEach(btn => { btn.disabled = true; });
      try {
        const blob  = await recStore.blob(meta);
        const jobId = await startUpload(recordingFile(blob, meta.mimeType, meta.updatedAt), {
          minSpeakers: meta.minSpeakers, maxSpeakers: meta.maxSpeakers,
          failureHint: 'The recording is still saved in this browser.',
        });
        if (jobId) await recStore.remove(meta.id);   // the server has it now
      } catch (e) {
        showNotice(`The stored recording could not be read (${e.message || e}).`, { kind: 'error', key: 'rec-store' });
      } finally {
        release();
        refreshRecoveryBox();
      }
    }

    async function saveRecovered(meta) {
      try {
        const blob = await recStore.blob(meta);
        triggerDownload(blob, recordingFile(blob, meta.mimeType, meta.updatedAt).name);
      } catch (e) {
        showNotice(`The stored recording could not be read (${e.message || e}).`, { kind: 'error', key: 'rec-store' });
      }
    }

    async function discardRecovered(meta) {
      if (!confirm('Discard this recording?\n\nIt has not been transcribed and cannot be restored.')) return;
      await recStore.remove(meta.id).catch(() => {});
      refreshRecoveryBox();
    }

    // ── Recording ─────────────────────────────────────────────────────────────

    let mediaRecorder   = null;
    let recordingStream = null;
    let meterRaf        = null;
    let timerInterval   = null;
    let recordStartTime = null;
    let isRecording     = false;

    async function populateDevices() {
      try {
        const devices = await navigator.mediaDevices.enumerateDevices();
        const inputs  = devices.filter(d => d.kind === 'audioinput');
        const sel     = document.getElementById('audio-device');
        sel.innerHTML = inputs.map(d =>
          `<option value="${d.deviceId}">${escapeHtml(d.label || 'Microphone ' + d.deviceId.slice(0,6))}</option>`
        ).join('');
      } catch (e) { console.warn('enumerateDevices:', e); }
    }

    // Getting the microphone takes a moment - longer when the browser asks
    // for permission first. A second click in that time (a double-click)
    // must not start a second recorder: the first one would never be stopped,
    // and would keep the microphone open and keep writing to browser storage.
    let _recordingStarting = false;

    async function toggleRecording() {
      if (isRecording) return stopRecording();
      if (_recordingStarting) return;
      _recordingStarting = true;
      try {
        await startRecording();
      } finally {
        _recordingStarting = false;
      }
    }

    async function startRecording() {
      const deviceId = document.getElementById('audio-device').value;
      try {
        const constraints = {
          audio: deviceId
            ? { deviceId: { exact: deviceId }, echoCancellation: false, noiseSuppression: false, autoGainControl: false }
            : { echoCancellation: false, noiseSuppression: false, autoGainControl: false }
        };
        recordingStream = await navigator.mediaDevices.getUserMedia(constraints);
      } catch (e) {
        alert('Cannot access the audio device: ' + e.message);
        return;
      }

      await populateDevices(); // re-enumerate with real labels now that permission is granted

      isRecording   = true;
      mediaRecorder = new MediaRecorder(recordingStream);
      // Everything about this one recording lives in `rec`, and the handlers
      // close over it, so a chunk or the stop event can never be attributed
      // to a recording started later.
      const now = Date.now();
      const rec = {
        meta: {
          id: crypto.randomUUID ? crypto.randomUUID() : `${now}-${Math.random().toString(16).slice(2)}`,
          startedAt: now, updatedAt: now,
          mimeType: mediaRecorder.mimeType || '',
          minSpeakers: document.getElementById('rec-min-speakers').value,
          maxSpeakers: document.getElementById('rec-max-speakers').value,
          chunks: 0, bytes: 0,
          stopped: false,
        },
        chunks: [],                  // also kept in memory: the upload does not depend on IndexedDB
        writes: Promise.resolve(),   // this recording's IndexedDB operations, strictly in order
        storeFailed: false,
        release: null,
      };
      rec.release = holdRecording(rec.meta.id);
      queueRecordingWrite(rec, () => recStore.putMeta({ ...rec.meta }));
      // Ask the browser not to evict this origin's storage under disk pressure.
      if (navigator.storage && navigator.storage.persist) navigator.storage.persist().catch(() => {});

      mediaRecorder.ondataavailable = e => { if (e.data.size > 0) storeRecordingChunk(rec, e.data); };
      mediaRecorder.onstop = () => onRecordingStop(rec);
      mediaRecorder.start(1000);   // a chunk every second: that is what gets persisted

      startMeter(recordingStream);
      startRecordTimer();

      const btn = document.getElementById('record-btn');
      btn.textContent = 'Stop & Transcribe';
      btn.classList.add('recording');
      document.getElementById('record-box').classList.add('active');
      document.getElementById('record-status-text').textContent = 'Recording…';
    }

    function queueRecordingWrite(rec, write) {
      // After a failed write nothing more is stored: what is in IndexedDB
      // then is the recording up to that point, without a hole in it.
      rec.writes = rec.writes.then(() => rec.storeFailed ? undefined : write()).catch(e => {
        console.warn('recording store:', e);
        if (rec.storeFailed) return;
        rec.storeFailed = true;
        showNotice('This recording is not being saved to disk by the browser. '
                 + 'Keep this tab open until it has been uploaded.', { kind: 'error', key: 'rec-store' });
      });
      return rec.writes;
    }

    function storeRecordingChunk(rec, blob) {
      const seq = rec.chunks.length;
      rec.chunks.push(blob);
      if (!rec.meta.mimeType) rec.meta.mimeType = blob.type || '';
      const bytes = blob.arrayBuffer();   // start reading now; the queue keeps the order
      queueRecordingWrite(rec, async () => {
        const data = await bytes;
        rec.meta.chunks    = seq + 1;
        rec.meta.bytes    += data.byteLength;
        rec.meta.updatedAt = Date.now();
        await recStore.append({ ...rec.meta }, seq, data);
      });
    }

    function stopRecording() {
      if (mediaRecorder?.state !== 'inactive') mediaRecorder.stop();
      recordingStream?.getTracks().forEach(t => t.stop());
      stopMeter();
      stopRecordTimer();
      isRecording = false;

      const btn = document.getElementById('record-btn');
      btn.textContent = 'Start Recording';
      btn.classList.remove('recording');
      document.getElementById('record-box').classList.remove('active');
      // The upload shows up as a job row below; the recorder itself is free again.
      document.getElementById('record-status-text').textContent = 'Ready to record';
    }

    async function onRecordingStop(rec) {
      const mimeType = rec.meta.mimeType || 'audio/webm';
      const file = recordingFile(new Blob(rec.chunks, { type: mimeType }), mimeType, Date.now());

      // The speaker hints as they are now; stored too, in case the upload
      // fails and the recording is sent later from the recovery box.
      rec.meta.minSpeakers = document.getElementById('rec-min-speakers').value;
      rec.meta.maxSpeakers = document.getElementById('rec-max-speakers').value;
      rec.meta.stopped = true;
      queueRecordingWrite(rec, () => recStore.putMeta({ ...rec.meta }));

      const jobId = await startUpload(file, {
        minSpeakers: rec.meta.minSpeakers, maxSpeakers: rec.meta.maxSpeakers,
        failureHint: rec.storeFailed ? '' : 'The recording is still saved in this browser.',
      });

      // Let the last chunk land before deleting, or it would be written
      // after the delete and linger as an orphan.
      await rec.writes;
      if (jobId) {
        await recStore.remove(rec.meta.id).catch(e => console.warn('recording store:', e));
      } else if (rec.storeFailed) {
        // Not uploaded and not in IndexedDB: this tab's memory holds the
        // only copy. Hand it to the user as a file before it can be lost.
        triggerDownload(file, file.name);
        showNotice('The recording could not be uploaded or kept in the browser, '
                 + 'so it was saved to your downloads folder instead.', { kind: 'error', key: 'rec-store' });
      }
      rec.release();
      refreshRecoveryBox();
    }

    // Leaving now would end the recording. (What was recorded up to the last
    // second is already stored and would be offered for recovery.)
    window.addEventListener('beforeunload', e => {
      if (!isRecording) return;
      e.preventDefault();
      e.returnValue = '';
    });

    // ── Level meter ───────────────────────────────────────────────────────────

    function startMeter(stream) {
      const ctx    = new AudioContext();
      const node   = ctx.createAnalyser();
      node.fftSize = 256;
      ctx.createMediaStreamSource(stream).connect(node);
      const data   = new Uint8Array(node.frequencyBinCount);
      const fill   = document.getElementById('meter-fill');
      function tick() {
        node.getByteFrequencyData(data);
        const avg = data.reduce((a, b) => a + b, 0) / data.length;
        fill.style.width = Math.min(100, avg * 3) + '%';
        meterRaf = requestAnimationFrame(tick);
      }
      tick();
    }

    function stopMeter() {
      if (meterRaf) cancelAnimationFrame(meterRaf);
      meterRaf = null;
      const fill = document.getElementById('meter-fill');
      if (fill) fill.style.width = '0%';
    }

    // ── Record timer ──────────────────────────────────────────────────────────

    function startRecordTimer() {
      recordStartTime = Date.now();
      const el = document.getElementById('record-timer');
      timerInterval = setInterval(() => {
        const ms = Date.now() - recordStartTime;
        const h  = Math.floor(ms / 3600000).toString().padStart(2, '0');
        const m  = Math.floor((ms % 3600000) / 60000).toString().padStart(2, '0');
        const s  = Math.floor((ms % 60000) / 1000).toString().padStart(2, '0');
        el.textContent = `${h}:${m}:${s}`;
      }, 1000);
    }

    function stopRecordTimer() {
      clearInterval(timerInterval);
      timerInterval = null;
      document.getElementById('record-timer').textContent = '00:00:00';
    }

    // ── Settings ──────────────────────────────────────────────────────────────

    const PROVIDERS = [
      { id: 'lmstudio',  label: 'LM Studio' },
      { id: 'ollama',    label: 'Ollama' },
      { id: 'gemini',    label: 'Gemini' },
      { id: 'anthropic', label: 'Anthropic' },
      { id: 'openai',    label: 'OpenAI' },
    ];

    const LOCAL_PROVIDERS = new Set(['lmstudio', 'ollama']);
    const DEFAULT_URLS    = { lmstudio: 'http://localhost:1234', ollama: 'http://localhost:11434' };
    const PROMPT_STYLES = [
      { id: 'meeting',   label: 'Meeting' },
      { id: 'call',      label: 'Phone call' },
      { id: 'interview', label: 'Interview' },
      { id: 'lecture',   label: 'Lecture' },
      { id: 'custom',    label: 'Custom' },
    ];

    let _settingsProvider = 'lmstudio';
    // Whether the Keychain holds an API key. The server only ever says that
    // one exists, never what it is.
    let _keyStored = false;
    let _settingsCfg = null;  // last-loaded server config — used to seed prompt style fields

    async function openSettings() {
      const overlay = document.getElementById('settings-overlay');
      overlay.style.display = 'flex';
      document.getElementById('test-result').textContent = '';
      document.getElementById('test-result').className = 'test-result';
      // Both buttons send the whole form. Until the saved settings are in it,
      // that would be the defaults, and saving them would replace the user's.
      const buttons = ['test-btn', 'settings-save-btn'].map(id => document.getElementById(id));
      buttons.forEach(b => { b.disabled = true; });

      const cfg = await fetch('/settings').then(r => r.json());
      _settingsProvider = cfg.provider || 'lmstudio';
      _keyStored = !!cfg.api_key_set;
      _settingsCfg = cfg;

      renderProviderTiles(_settingsProvider);
      renderPromptStyleFields(cfg.prompt_style || 'meeting', cfg.custom_prompt || '');
      buttons.forEach(b => { b.disabled = false; });
      // Last: this waits for the provider's model list, which can take seconds.
      await renderSettingsFields(_settingsProvider, cfg);
    }

    function renderPromptStyleFields(style, customPrompt) {
      const container = document.getElementById('settings-prompt-section');
      if (!container) return;
      const opts = PROMPT_STYLES.map(p =>
        `<option value="${p.id}"${p.id === style ? ' selected' : ''}>${p.label}</option>`
      ).join('');
      container.innerHTML = `
        <div class="settings-field">
          <label>Summary style</label>
          <select id="sf-prompt-style" onchange="onPromptStyleChange()">${opts}</select>
        </div>
        <div class="settings-field" id="sf-custom-prompt-row" style="display:${style === 'custom' ? '' : 'none'}">
          <label>Custom prompt</label>
          <textarea id="sf-custom-prompt" rows="6" placeholder="Use {transcript} as a placeholder for the transcript text. If you omit it, the transcript is appended at the end.">${escapeHtml(customPrompt)}</textarea>
        </div>`;
    }

    function onPromptStyleChange() {
      const sel = document.getElementById('sf-prompt-style');
      const row = document.getElementById('sf-custom-prompt-row');
      if (sel && row) row.style.display = sel.value === 'custom' ? '' : 'none';
    }

    async function fetchModels(provider, baseUrl, apiKey) {
      try {
        const res = await fetch('/models', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          // A key only when one was typed; the server knows the stored one.
          body: JSON.stringify({ provider, base_url: baseUrl || '', ...(apiKey ? { api_key: apiKey } : {}) }),
        });
        return await res.json();
      } catch (e) {
        return { models: [], error: String(e) };
      }
    }

    function closeSettings() {
      document.getElementById('settings-overlay').style.display = 'none';
    }

    function closeSettingsIfOutside(e) {
      if (e.target === document.getElementById('settings-overlay')) closeSettings();
    }

    function renderProviderTiles(active) {
      document.getElementById('provider-tiles').innerHTML = PROVIDERS.map(p =>
        `<button class="provider-tile${p.id === active ? ' active' : ''}" onclick="selectProvider('${p.id}')">${p.label}</button>`
      ).join('');
    }

    async function renderSettingsFields(provider, cfg = {}) {
      const fields = document.getElementById('settings-fields');
      const isLocal = LOCAL_PROVIDERS.has(provider);
      const urlVal = cfg.base_url || DEFAULT_URLS[provider] || '';

      if (isLocal) {
        fields.innerHTML = `
          <div class="settings-field">
            <label>Base URL</label>
            <input type="text" id="sf-url" value="${escapeHtml(urlVal)}" placeholder="${DEFAULT_URLS[provider]}">
          </div>
          <div class="settings-field">
            <label>Model</label>
            <select id="sf-model" disabled><option>Loading…</option></select>
            <div class="model-hint" id="sf-model-hint"></div>
          </div>
          <div class="model-hint" id="sf-key-status"></div>`;
        document.getElementById('sf-url').addEventListener('blur', () => populateModelDropdown(provider, cfg.model));
      } else {
        fields.innerHTML = `
          <div class="settings-field">
            <label>API Key</label>
            <div class="key-row">
              <input type="password" id="sf-key" autocomplete="off">
              <button class="eye-btn" onclick="toggleKeyVisibility()" id="eye-btn">👁</button>
            </div>
            <div class="model-hint" id="sf-key-status"></div>
          </div>
          <div class="settings-field">
            <label>Model</label>
            <select id="sf-model" disabled><option>Loading…</option></select>
            <div class="model-hint" id="sf-model-hint"></div>
          </div>`;
        // With a key the provider itself can be asked which models there are.
        document.getElementById('sf-key').addEventListener('change', () => populateModelDropdown(provider, cfg.model));
      }
      document.getElementById('test-result').textContent = '';
      document.getElementById('test-result').className = 'test-result';
      renderKeyStatus();

      _modelInForce = cfg.model || '';
      await populateModelDropdown(provider, cfg.model);
    }

    // Says whether a key is stored and offers the one way to delete it. Shown
    // for local providers too: the key stays in the Keychain while one of
    // them is selected, and the user should be able to see and remove it.
    function renderKeyStatus(note = '') {
      const el = document.getElementById('sf-key-status');
      if (!el) return;
      const input = document.getElementById('sf-key');
      if (input) input.placeholder = _keyStored ? '••••••••••••••••••••' : 'Enter API key';
      el.textContent = note;
      if (!_keyStored) return;
      el.append(input
        ? 'A key is stored in the Keychain (one key, used for whichever cloud provider is selected). Leave the field empty to keep it. '
        : 'An API key for cloud providers is stored in the Keychain. ');
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.id = 'sf-key-remove';
      btn.className = 'link-btn';
      btn.textContent = 'Remove stored key';
      btn.addEventListener('click', removeStoredKey);
      el.appendChild(btn);
    }

    async function removeStoredKey() {
      if (!confirm('Remove the stored API key from the Keychain?\n\nCloud providers will not work until a key is entered again.')) return;
      let ok = false;
      try {
        // Nothing but the flag: the server keeps every setting that is not
        // in the request, so this does not save the rest of the form.
        const res = await fetch('/settings', {
          method: 'POST', headers: JSON_HEADERS, body: JSON.stringify({ clear_api_key: true }),
        });
        ok = res.ok;
      } catch (e) { /* reported below */ }
      if (ok) _keyStored = false;
      renderKeyStatus(ok ? 'The stored key was removed.' : 'The key could not be removed. ');
    }

    let _modelsSeq = 0;   // the latest request for a model list wins
    // The model that counts while the picker has no list to choose from: it is
    // loading, or the provider did not answer. Typing a key reloads the list
    // the moment the field loses focus - which is what clicking Save does.
    let _modelInForce = '';

    function selectedModel() {
      const select = document.getElementById('sf-model');
      return (!select || select.disabled ? _modelInForce : select.value).trim();
    }

    async function populateModelDropdown(provider, savedModel) {
      const select = document.getElementById('sf-model');
      const hint   = document.getElementById('sf-model-hint');
      if (!select) return;
      const baseUrl = LOCAL_PROVIDERS.has(provider) ? (document.getElementById('sf-url')?.value || DEFAULT_URLS[provider]) : '';
      const typedKey = (document.getElementById('sf-key')?.value || '').trim();
      const chosen = _modelInForce = selectedModel();   // picked before the list was reloaded
      const seq = ++_modelsSeq;
      select.disabled = true;
      select.innerHTML = '<option>Loading…</option>';
      hint.textContent = '';
      hint.className = 'model-hint';

      const { models = [], error, note, default: suggested } = await fetchModels(provider, baseUrl, typedKey);
      if (seq !== _modelsSeq) return;

      if (error) {
        select.innerHTML = '<option value="">— unavailable —</option>';
        hint.textContent = error;
        hint.className = 'model-hint error';
        return;
      }
      if (models.length === 0) {
        select.innerHTML = '<option value="">— no models found —</option>';
        if (provider === 'lmstudio') hint.textContent = 'Load a model in LM Studio and try again.';
        if (provider === 'ollama')   hint.textContent = 'Pull a model first, e.g. `ollama pull llama3.2:3b`.';
        return;
      }

      const options = models.map(m =>
        `<option value="${escapeHtml(m)}"${m === savedModel ? ' selected' : ''}>${escapeHtml(m)}</option>`
      );
      // If saved model is not in the fetched list, add it as a sticky option so it stays selected
      if (savedModel && !models.includes(savedModel)) {
        options.unshift(`<option value="${escapeHtml(savedModel)}" selected>${escapeHtml(savedModel)} (saved, not currently available)</option>`);
      }
      select.innerHTML = options.join('');
      const preset = models.includes(chosen) ? chosen : savedModel ? null : suggested;
      if (preset && models.includes(preset)) select.value = preset;
      select.disabled = false;
      if (note) hint.textContent = note;
    }

    async function selectProvider(provider) {
      _settingsProvider = provider;
      renderProviderTiles(provider);
      await renderSettingsFields(provider);
    }

    function toggleKeyVisibility() {
      const inp = document.getElementById('sf-key');
      const btn = document.getElementById('eye-btn');
      if (!inp) return;
      inp.type = inp.type === 'password' ? 'text' : 'password';
      btn.textContent = inp.type === 'password' ? '👁' : '🙈';
    }

    function collectSettingsPayload() {
      const isLocal = LOCAL_PROVIDERS.has(_settingsProvider);
      const payload = { provider: _settingsProvider };
      if (isLocal) {
        payload.base_url = (document.getElementById('sf-url')?.value || '').trim();
        payload.model    = selectedModel();
      } else {
        payload.model   = selectedModel();
        payload.base_url = '';
      }
      // The key goes into the request only when one was typed. Without the
      // field the server leaves the stored key alone (and "Test Connection"
      // uses it); an empty key is never sent. Deleting the key is its own
      // explicit action, see removeStoredKey().
      const typedKey = (document.getElementById('sf-key')?.value || '').trim();
      if (typedKey) payload.api_key = typedKey;
      payload.prompt_style  = document.getElementById('sf-prompt-style')?.value || 'meeting';
      payload.custom_prompt = document.getElementById('sf-custom-prompt')?.value || '';
      return payload;
    }

    async function testProvider() {
      const payload = collectSettingsPayload();
      const btn = document.getElementById('test-btn');
      const res = document.getElementById('test-result');
      btn.disabled = true;
      res.textContent = 'Testing…';
      res.className = 'test-result';

      const data = await fetch('/settings/test', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      }).then(r => r.json());

      btn.disabled = false;
      res.textContent = data.ok ? '✓ ' + data.message : '✗ ' + data.message;
      res.className = 'test-result ' + (data.ok ? 'ok' : 'error');
    }

    async function saveSettings() {
      const payload = collectSettingsPayload();
      let ok = false;
      try {
        const res = await fetch('/settings', {
          method: 'POST', headers: JSON_HEADERS, body: JSON.stringify(payload),
        });
        ok = res.ok;
      } catch (e) { /* shown on the button below */ }

      if (ok && payload.api_key) {
        // The typed key is the stored key now; the field goes back to dots.
        _keyStored = true;
        const input = document.getElementById('sf-key');
        if (input) input.value = '';
        renderKeyStatus();
      }
      const btn = document.getElementById('settings-save-btn');
      const prev = btn.textContent;
      btn.textContent = ok ? 'Saved ✓' : 'Not saved ✗';
      btn.style.background  = ok ? '#3d6b50' : '#c0392b';
      btn.style.borderColor = ok ? '#3d6b50' : '#c0392b';
      setTimeout(() => {
        btn.textContent = prev;
        btn.style.background = '';
        btn.style.borderColor = '';
      }, 2000);
    }

    // ── Glossary ──────────────────────────────────────────────────────────────
    // Terms the recogniser should know, each with the wrong forms it tends to
    // come out as. The terms bias new transcriptions on the server. A wrong
    // form found in a transcript is offered for replacement, never replaced
    // by itself: "Review" shows where and how often it occurs, and only the
    // buttons shown there replace - sending along the count that was shown,
    // so the server refuses if the archive no longer matches it.

    async function glossaryCall(method, url, body) {
      try {
        const res = await fetch(url, body === undefined ? { method }
          : { method, headers: JSON_HEADERS, body: JSON.stringify(body) });
        let data = null;
        try { data = await res.json(); } catch (e) { /* not JSON */ }
        return { ok: res.ok, status: res.status, data };
      } catch (e) {
        return { ok: false, status: 0, data: null };
      }
    }

    const callError = r =>
      (r.data && typeof r.data.error === 'string' && r.data.error)
      || (r.status ? `the server answered HTTP ${r.status}` : 'the server could not be reached');

    const times = n => `${n}×`;
    const transcriptsLabel = n => n === 1 ? '1 transcript' : `${n} transcripts`;

    // One row per (wrong form → term) pair that was found. `entryId` is the
    // transcript on screen, or null in the glossary manager, where only
    // "everywhere" can be replaced. `rerender` reloads the rows.
    function renderPairs(container, pairs, { entryId = null, rerender, note = '' }) {
      container.innerHTML = '';
      for (const pair of pairs) {
        const row = document.createElement('div');
        row.className = 'glossary-pair';
        row.dataset.form = pair.form;
        row.dataset.term = pair.term;

        const line = document.createElement('div');
        line.className = 'pair-line';
        const what = document.createElement('span');
        what.className = 'pair-what';
        const form = document.createElement('span');
        form.className = 'pair-form';
        form.textContent = pair.form;
        const term = document.createElement('span');
        term.className = 'pair-term';
        term.textContent = pair.term;
        what.append('“', form, '” → ', term);
        const counts = document.createElement('span');
        counts.className = 'pair-counts';
        const inArchive = `${times(pair.archive.count)} in ${transcriptsLabel(pair.archive.transcripts.length)}`;
        counts.textContent = pair.here
          ? `${times(pair.here.count)} here · ${inArchive} in the archive` : inArchive;
        const review = document.createElement('button');
        review.type = 'button';
        review.className = 'dl-btn pair-review';
        review.textContent = 'Review';
        line.append(what, counts, review);
        row.appendChild(line);

        const detail = document.createElement('div');
        detail.className = 'pair-detail';
        detail.style.display = 'none';
        const shown = pair.here ? pair.here.examples : pair.archive.examples;
        for (const ex of shown) {
          const p = document.createElement('div');
          p.className = 'pair-example';
          const mark = document.createElement('mark');
          mark.textContent = ex.match;
          p.append(ex.before, mark, ex.after);
          detail.appendChild(p);
        }
        const where = document.createElement('div');
        where.className = 'pair-where';
        const names = pair.archive.transcripts.slice(0, 6).map(t => `${t.filename} (${t.count})`);
        const more = pair.archive.transcripts.length - names.length;
        where.textContent = `In the archive: ${names.join(', ')}${more > 0 ? ` and ${more} more` : ''}.`;
        detail.appendChild(where);

        const actions = document.createElement('div');
        actions.className = 'pair-actions';
        const addAction = (cls, label, scopeEntryId, expect) => {
          const btn = document.createElement('button');
          btn.type = 'button';
          btn.className = `dl-btn ${cls}`;
          btn.textContent = label;
          btn.addEventListener('click', async () => {
            actions.querySelectorAll('button').forEach(b => { b.disabled = true; });
            await replacePair(pair, scopeEntryId, expect, rerender);
          });
          actions.appendChild(btn);
        };
        if (pair.here) {
          addAction('pair-replace-here', `Replace ${pair.here.count} in this transcript`, entryId, pair.here.count);
        }
        if (!pair.here || pair.archive.count > pair.here.count) {
          addAction('pair-replace-all',
            `Replace all ${pair.archive.count} in ${transcriptsLabel(pair.archive.transcripts.length)}`,
            null, pair.archive.count);
        }
        const cancel = document.createElement('button');
        cancel.type = 'button';
        cancel.className = 'dl-btn pair-cancel';
        cancel.textContent = 'Cancel';
        cancel.addEventListener('click', () => { detail.style.display = 'none'; });
        actions.appendChild(cancel);
        detail.appendChild(actions);
        row.appendChild(detail);

        review.addEventListener('click', () => {
          detail.style.display = detail.style.display === 'none' ? '' : 'none';
        });
        container.appendChild(row);
      }
      if (note) {
        const el = document.createElement('div');
        el.className = 'pair-note';
        el.textContent = note;
        container.appendChild(el);
      }
    }

    // The confirmed step. `expect` is the count the button showed and
    // `term` the term the row showed; the server replaces nothing if either
    // is no longer what it has (another tab edited the glossary, or a
    // transcript arrived).
    async function replacePair(pair, entryId, expect, rerender) {
      const r = await glossaryCall('POST', `/glossary/${pair.glossary_id}/replace`,
                                   { form: pair.form, term: pair.term, expect, entry_id: entryId });
      if (r.ok) {
        const done = r.data;
        const where = done.entries.length === 1 ? '' : ` in ${transcriptsLabel(done.entries.length)}`;
        showNotice(`Replaced ${times(done.count)} “${done.wrong_form}” with “${done.term}”${where}.`, {
          key: 'glossary-replace', actionLabel: 'Undo', onAction: () => undoReplacement(done.id),
        });
        await afterGlossaryChange(done.entries.map(e => e.id));
        return rerender();
      }
      if (r.status === 409) {
        // The archive holds a different number of matches than was shown, or
        // the glossary entry another term.
        return rerender('The transcripts or the glossary have changed since this was shown. Nothing was replaced - please review again.');
      }
      showNotice(`Nothing was replaced: ${callError(r)}.`, { kind: 'error', key: 'glossary-replace' });
      return rerender();
    }

    async function undoReplacement(id) {
      const r = await glossaryCall('POST', `/glossary/replacements/${id}/undo`);
      if (!r.ok) {
        showNotice(`The replacement could not be undone: ${callError(r)}.`, { kind: 'error', key: 'glossary-replace' });
        return;
      }
      const undone = r.data;
      showNotice(undone.already_undone
        ? 'That replacement had already been undone.'
        : `Restored “${undone.wrong_form}” in ${undone.count === 1 ? '1 place' : `${undone.count} places`}.`,
        { key: 'glossary-replace' });
      await afterGlossaryChange(undone.entries.map(e => e.id));
      if (glossaryOpen()) renderGlossary();
    }

    // A replacement or its undo changed these archive entries.
    async function afterGlossaryChange(entryIds) {
      const id = currentEntryId;
      if (!id || !entryIds.includes(id)) return;
      // The same entry, with new words: re-render the transcript in place.
      // The audio, the names and the summary are not touched.
      const seq = viewSeq;
      let entry = null;
      try {
        const res = await fetch(`/archive/${id}`);
        if (res.ok) entry = await res.json();
      } catch (e) { /* reported below */ }
      if (seq !== viewSeq) return;
      if (!entry) {
        showNotice('The transcript was changed but could not be reloaded - open it again.', { kind: 'error', key: 'open-entry' });
        return;
      }
      renderTranscript(entry.segments, entry.layout);
      syncKaraoke();
      loadGlossaryHits(id);
    }

    // ── Known wrong forms in the transcript on screen ──

    const glossaryHitsEl = document.getElementById('glossary-hits');

    function clearGlossaryHits() {
      glossaryHitsEl.style.display = 'none';
      glossaryHitsEl.innerHTML = '';
    }

    async function loadGlossaryHits(id, note = '') {
      const seq = viewSeq;
      const r = await glossaryCall('GET', `/glossary/occurrences?entry_id=${encodeURIComponent(id)}`);
      if (seq !== viewSeq || currentEntryId !== id) return;   // another entry is on screen by now
      const pairs = r.ok ? r.data.pairs : [];
      if (!pairs.length && !note) return clearGlossaryHits();
      glossaryHitsEl.innerHTML = '';
      const head = document.createElement('div');
      head.className = 'glossary-head';
      head.textContent = 'Known mis-hearings in this transcript';
      const list = document.createElement('div');
      glossaryHitsEl.append(head, list);
      renderPairs(list, pairs, { entryId: id, note, rerender: n => loadGlossaryHits(id, n || '') });
      glossaryHitsEl.style.display = 'block';
    }

    // ── Glossary manager ──

    const glossaryOverlay = document.getElementById('glossary-overlay');
    const glossaryOpen = () => glossaryOverlay.style.display !== 'none';

    function openGlossary() {
      glossaryOverlay.style.display = 'flex';
      setGlossaryError('');
      // Opening shows what is stored: edits abandoned when the manager was
      // last closed are not brought back.
      document.getElementById('glossary-list').innerHTML = '';
      return renderGlossary();
    }

    function closeGlossary() {
      if (!glossaryOpen()) return;
      glossaryOverlay.style.display = 'none';
      // Terms or wrong forms may have changed: what is offered for the
      // transcript on screen follows.
      if (currentEntryId) loadGlossaryHits(currentEntryId);
    }

    function setGlossaryError(text) {
      document.getElementById('glossary-error').textContent = text;
    }

    const parseForms = text => text.split(',').map(f => f.trim()).filter(Boolean);

    let _glossarySeq = 0;

    async function renderGlossary(note = '') {
      const seq = ++_glossarySeq;
      const [list, found, log] = await Promise.all([
        glossaryCall('GET', '/glossary'),
        glossaryCall('GET', '/glossary/occurrences'),
        glossaryCall('GET', '/glossary/replacements'),
      ]);
      if (seq !== _glossarySeq) return;   // a newer render is on its way
      const listEl   = document.getElementById('glossary-list');
      const statusEl = document.getElementById('glossary-status');
      const foundEl  = document.getElementById('glossary-found');
      const logEl    = document.getElementById('glossary-replacements');
      // The list is rebuilt after every change - a term added, another row
      // saved, a replacement made. What was typed into a row and not saved
      // yet is carried over; rebuilding used to drop it without a word.
      const unsaved = new Map();
      for (const row of listEl.querySelectorAll('.glossary-entry')) {
        const term = row.querySelector('.g-term'), forms = row.querySelector('.g-forms');
        if (term.value !== term.defaultValue || forms.value !== forms.defaultValue) {
          unsaved.set(row.dataset.id, { term: term.value, forms: forms.value });
        }
      }
      foundEl.innerHTML = logEl.innerHTML = '';
      if (!list.ok) {
        // The rows stay as they are: they may hold what was just typed.
        statusEl.textContent = '';
        setGlossaryError(`The glossary could not be loaded: ${callError(list)}.`);
        return;
      }
      listEl.innerHTML = '';

      const { entries, prompt } = list.data;
      for (const entry of entries) {
        const row = glossaryEntryRow(entry);
        const typed = unsaved.get(String(entry.id));
        if (typed) {
          row.querySelector('.g-term').value  = typed.term;
          row.querySelector('.g-forms').value = typed.forms;
        }
        listEl.appendChild(row);
      }
      document.getElementById('glossary-cols').style.display = entries.length ? '' : 'none';
      const left = entries.length - prompt.sent;
      statusEl.textContent = !entries.length ? 'No terms yet.'
        : left > 0
          ? `${prompt.sent} of ${entries.length} terms fit the recogniser's context (${prompt.tokens} of ${prompt.max_tokens} tokens). `
            + `The last ${left === 1 ? 'one is' : `${left} are`} stored but not sent; delete terms you no longer need to make room.`
          : `All ${entries.length === 1 ? 'of 1 term' : `${entries.length} terms`} are sent to the recogniser (${prompt.tokens} of ${prompt.max_tokens} tokens).`;

      const pairs = found.ok ? found.data.pairs : [];
      if (pairs.length || note) {
        const head = document.createElement('div');
        head.className = 'glossary-head';
        head.textContent = 'Wrong forms found in the archive';
        const rows = document.createElement('div');
        foundEl.append(head, rows);
        renderPairs(rows, pairs, { rerender: n => renderGlossary(n || ''), note });
      }

      const replacements = log.ok ? log.data.replacements : [];
      if (replacements.length) {
        const head = document.createElement('div');
        head.className = 'glossary-head';
        head.textContent = 'Recent replacements';
        logEl.appendChild(head);
        for (const rep of replacements) {
          const row = document.createElement('div');
          row.className = 'glossary-replacement';
          const text = document.createElement('span');
          text.textContent = `“${rep.wrong_form}” → ${rep.term} · ${times(rep.count)} in ${transcriptsLabel(rep.transcripts)}`;
          const undo = document.createElement('button');
          undo.type = 'button';
          undo.className = 'dl-btn replacement-undo';
          undo.textContent = 'Undo';
          undo.addEventListener('click', () => { undo.disabled = true; undoReplacement(rep.id); });
          row.append(text, undo);
          logEl.appendChild(row);
        }
      }
    }

    function glossaryEntryRow(entry) {
      const row = document.createElement('div');
      row.className = 'glossary-entry' + (entry.in_prompt ? '' : ' not-sent');
      row.dataset.id = entry.id;
      const term = document.createElement('input');
      term.type = 'text';
      term.className = 'g-term';
      term.maxLength = 80;
      // defaultValue is what is stored; renderGlossary() compares against it
      // to tell an edit that has not been saved.
      term.defaultValue = term.value = entry.term;
      term.setAttribute('aria-label', 'Term');
      const forms = document.createElement('input');
      forms.type = 'text';
      forms.className = 'g-forms';
      forms.defaultValue = forms.value = entry.wrong_forms.join(', ');
      forms.placeholder = 'Comes out as (comma-separated, optional)';
      forms.setAttribute('aria-label', `Wrong forms of ${entry.term}`);
      const save = document.createElement('button');
      save.type = 'button';
      save.className = 'dl-btn g-save';
      save.textContent = 'Save';
      const del = document.createElement('button');
      del.type = 'button';
      del.className = 'entry-delete g-delete';
      del.title = 'Delete';
      del.textContent = '✕';

      const submit = async () => {
        setGlossaryError('');
        const r = await glossaryCall('PUT', `/glossary/${entry.id}`,
                                     { term: term.value, wrong_forms: parseForms(forms.value) });
        if (!r.ok) return setGlossaryError(`Not saved: ${callError(r)}`);
        // Saved: the row is rebuilt from what the server stored.
        term.defaultValue = term.value;
        forms.defaultValue = forms.value;
        renderGlossary();
      };
      save.addEventListener('click', submit);
      for (const input of [term, forms]) {
        input.addEventListener('keydown', e => { if (e.key === 'Enter') { e.preventDefault(); submit(); } });
      }
      del.addEventListener('click', async () => {
        if (!confirm(`Remove “${entry.term}” from the glossary?\n\nReplacements already made with it stay as they are.`)) return;
        setGlossaryError('');
        const r = await glossaryCall('DELETE', `/glossary/${entry.id}`);
        if (!r.ok && r.status !== 404) return setGlossaryError(`Not deleted: ${callError(r)}`);
        renderGlossary();
      });
      row.append(term, forms, save, del);
      if (!entry.in_prompt) {
        const flag = document.createElement('div');
        flag.className = 'glossary-entry-note';
        flag.textContent = 'Stored, but not sent to the recogniser: its context is full.';
        row.appendChild(flag);
      }
      return row;
    }

    document.getElementById('glossary-add').addEventListener('submit', async e => {
      e.preventDefault();
      const term  = document.getElementById('glossary-new-term');
      const forms = document.getElementById('glossary-new-forms');
      setGlossaryError('');
      const r = await glossaryCall('POST', '/glossary', { term: term.value, wrong_forms: parseForms(forms.value) });
      if (!r.ok) return setGlossaryError(`Not added: ${callError(r)}`);
      term.value = forms.value = '';
      await renderGlossary();
      term.focus();
    });

    // ── Summarize ─────────────────────────────────────────────────────────────

    let _summaryEs = null;

    async function requestSummary() {
      // Bound to the entry on screen at the click. After every wait below,
      // onScreen() says whether that entry is still the one being shown.
      const id = currentEntryId;
      if (!id) return;
      const seq = viewSeq;
      const onScreen = () => seq === viewSeq;

      // Names typed a moment ago must have reached the archive before the
      // server builds the prompt from it.
      await flushNamesSave();
      // Check provider is configured
      const cfg = await fetch('/settings').then(r => r.json());
      if (!onScreen()) return;

      const summarySection  = document.getElementById('summary-section');
      const summaryContent  = document.getElementById('summary-content');
      const summaryLoading  = document.getElementById('summary-loading');
      const summaryError    = document.getElementById('summary-error');
      const summarizeBtn    = document.getElementById('summarize-btn');

      summarySection.style.display = 'block';
      document.getElementById('summary-chevron').classList.remove('collapsed');
      document.getElementById('summary-body').style.display = '';

      if (!cfg.provider) {
        summaryContent.innerHTML = '';
        summaryLoading.style.display = 'none';
        summaryError.style.display = 'block';
        summaryError.innerHTML = 'No AI provider configured. Open Settings (⚙ top right) to set one up.';
        return;
      }

      summaryError.style.display = 'none';
      summaryLoading.style.display = 'flex';
      document.getElementById('summary-stage-text').textContent = 'Summarizing…';
      summaryContent.innerHTML = '';
      summarizeBtn.disabled = true;

      if (_summaryEs) { _summaryEs.close(); _summaryEs = null; }

      // Until the new summary is there the old one stays in the archive, and
      // it comes back to the screen if this attempt fails.
      const previous = _shownSummary;
      _shownSummary = null;
      const fail = message => {
        summaryLoading.style.display = 'none';
        summaryError.style.display = 'block';
        summaryError.textContent = message;
        summarizeBtn.disabled = false;
        renderSummary(previous);
      };

      let accumulated = '';
      // The handlers work on their own stream `es`, not on whatever
      // _summaryEs points to by then. When the entry is no longer on screen
      // (the user switched tabs) the stream is left running so the server
      // still saves the summary, but the page is not touched. Showing any
      // entry closes it (resetSummaryPanel).
      const es = new EventSource(`/summarize/${id}`);
      _summaryEs = es;
      const end = () => { es.close(); if (_summaryEs === es) _summaryEs = null; };
      es.onmessage = e => {
        const data = JSON.parse(e.data);
        if (data.type === 'done' || data.type === 'error') end();
        if (!onScreen()) return;
        if (data.type === 'stage') {
          // A built-in style is written as JSON, with quotes that are checked
          // at the end. The server says how far the model is instead.
          document.getElementById('summary-stage-text').textContent = data.message;
        }
        if (data.type === 'token') {
          accumulated += data.text;
          summaryContent.textContent = accumulated;
        }
        if (data.type === 'done') {
          summaryLoading.style.display = 'none';
          renderSummary(data.summary);
          summarizeBtn.textContent = '↻ Regenerate';
          summarizeBtn.disabled = false;
        }
        if (data.type === 'error') {
          fail(data.message);
        }
      };
      es.onerror = () => {
        end();
        if (!onScreen()) return;
        fail('Connection error — is the server running?');
      };
    }

    // The summary on screen: text, or the structure described in
    // app/summary.py. null while there is none.
    let _shownSummary = null;

    function renderSummary(summary) {
      _shownSummary = summary || null;
      document.getElementById('summary-content').innerHTML = summary ? summaryHtml(summary) : '';
    }

    // Everything a model wrote goes through escapeHtml here before it becomes
    // markup, in both kinds of summary. `seek: false` is for print.
    function summaryHtml(summary, { seek = true } = {}) {
      if (typeof summary === 'string') return markdownHtml(summary);
      const text = s => withNames(escapeHtml(s));
      const time = t => typeof t !== 'number' ? '' : seek
        ? `<button type="button" class="summary-time" data-start="${t}" title="Play from here">${clock(t)}</button>`
        : `<span class="summary-time">${clock(t)}</span>`;
      const item = i => `<li>${i.label ? `<strong>${text(i.label)}:</strong> ` : ''}${text(i.text)}${i.due ? ` <em>(${text(i.due)})</em>` : ''}${
        i.verified
          ? `<div class="summary-quote">“${escapeHtml(i.quote)}” <span class="summary-who">${text(i.speaker)}</span> ${time(i.start)}</div>`
          : '<div class="summary-note">No matching passage in the transcript - check this one.</div>'}</li>`;
      return [
        summary.incomplete ? '<p class="summary-note">The model\'s answer was cut off; this summary is incomplete.</p>' : '',
        summary.overview ? `<p>${text(summary.overview)}</p>` : '',
        ...summary.sections.map(s => `<h4>${escapeHtml(s.heading)}</h4><ul>${s.items.map(item).join('')}</ul>`),
        summary.parts > 1 ? `<p class="summary-note">Written in ${Number(summary.parts)} parts, because the transcript did not fit the model's context window.</p>` : '',
      ].join('');
    }

    // Speakers appear in a summary by label (SPEAKER_00), so that a name given
    // or changed later shows here too. Takes and returns escaped text.
    function withNames(html) {
      return html.replace(/SPEAKER_\d+/g, id => escapeHtml(displayName(id)));
    }

    // The part of Markdown that models write: headings, nested lists, quotes,
    // code blocks, emphasis. For custom prompts and summaries from before
    // there was a structure. No links or images: a model has none to give,
    // and one it made up should not be there to click.
    function markdownHtml(source) {
      const inline = s => withNames(escapeHtml(s)
        .replace(/`([^`]+)`/g, '<code>$1</code>')
        .replace(/\*\*(?=\S)(.+?)\*\*/g, '<strong>$1</strong>')
        .replace(/(^|[^\w*])\*(?=[^\s*])([^*]+?)\*(?![\w*])/g, '$1<em>$2</em>')
        .replace(/(^|\W)__(?=\S)(.+?)__(?!\w)/g, '$1<strong>$2</strong>')
        .replace(/(^|\W)_(?=[^\s_])([^_]+?)_(?!\w)/g, '$1<em>$2</em>'));

      const out = [];
      const lists = [];        // open lists: { tag, indent }
      let paragraph = [], quote = [], code = null;
      const flush = () => {
        if (paragraph.length) out.push(`<p>${paragraph.map(inline).join('<br>')}</p>`);
        if (quote.length) out.push(`<blockquote>${quote.map(inline).join('<br>')}</blockquote>`);
        paragraph = []; quote = [];
      };
      const closeLists = (indent = -1) => {
        while (lists.length && lists[lists.length - 1].indent > indent) out.push(`</li></${lists.pop().tag}>`);
      };

      for (const raw of source.replace(/\r\n?/g, '\n').split('\n')) {
        const line = raw.replace(/\t/g, '    ').trimEnd();
        if (/^\s*```/.test(line)) {
          if (code === null) { flush(); closeLists(); code = []; }
          else { out.push(`<pre>${escapeHtml(code.join('\n'))}</pre>`); code = null; }
          continue;
        }
        if (code !== null) { code.push(raw); continue; }
        if (!line.trim()) { flush(); continue; }

        let m;
        if ((m = line.match(/^\s*(#{1,6})\s+(.+?)\s*#*$/))) {
          flush(); closeLists();
          const level = Math.min(5, m[1].length + 2);   // below the page's own headings
          out.push(`<h${level}>${inline(m[2])}</h${level}>`);
        } else if (/^\s*([-*_])(\s*\1){2,}$/.test(line)) {
          flush(); closeLists();
          out.push('<hr>');
        } else if ((m = line.match(/^(\s*)(?:[-•*+]|(\d{1,4})[.)])\s+(.*)$/))) {
          flush();
          const indent = m[1].length, tag = m[2] ? 'ol' : 'ul';
          closeLists(indent);
          const top = lists[lists.length - 1];
          if (top && top.indent === indent && top.tag === tag) {
            out.push('</li>');
          } else {
            if (top && top.indent === indent) closeLists(indent - 1);
            out.push(tag === 'ol' && m[2] !== '1' ? `<ol start="${m[2]}">` : `<${tag}>`);
            lists.push({ tag, indent });
          }
          out.push(`<li>${inline(m[3])}`);
        } else if ((m = line.match(/^\s*>\s?(.*)$/))) {
          if (paragraph.length) flush();
          quote.push(m[1]);
        } else if (lists.length && /^\s/.test(line)) {
          // Indented text goes on with the list item above it.
          flush();
          out.push(`<br>${inline(line.trim())}`);
        } else {
          if (quote.length) flush();
          closeLists();
          paragraph.push(line.trim());
        }
      }
      if (code !== null) out.push(`<pre>${escapeHtml(code.join('\n'))}</pre>`);
      flush();
      closeLists();
      return out.join('');
    }

    // A time in the summary plays the recording from there. Without audio, or
    // if its file is gone, it goes to the place in the transcript.
    document.getElementById('summary-content').addEventListener('click', e => {
      const button = e.target.closest('.summary-time');
      if (!button) return;
      const start = parseFloat(button.dataset.start);
      if (audioPlayer.getAttribute('src') && !audioPlayer.error) {
        audioPlayer.currentTime = start;
        playAudio();
        return;
      }
      const turns = [...transcriptEl.querySelectorAll('.turn')];
      const target = _wordIndex[findWordIdx(start + 0.01)]?.el
        || turns.filter(t => parseFloat(t.dataset.start) <= start + 0.01).pop();
      target?.scrollIntoView({ behavior: 'smooth', block: 'center' });
    });

    function toggleSummaryPanel() {
      const body    = document.getElementById('summary-body');
      const chevron = document.getElementById('summary-chevron');
      const hidden  = body.style.display === 'none';
      body.style.display = hidden ? '' : 'none';
      chevron.classList.toggle('collapsed', !hidden);
    }

    function resetSummaryPanel() {
      document.getElementById('summary-section').style.display = 'none';
      renderSummary(null);
      document.getElementById('summary-loading').style.display = 'none';
      document.getElementById('summary-error').style.display = 'none';
      document.getElementById('summary-body').style.display = '';
      document.getElementById('summary-chevron').classList.remove('collapsed');
      const btn = document.getElementById('summarize-btn');
      btn.textContent = '✦ Summarize';
      btn.disabled = false;
      if (_summaryEs) { _summaryEs.close(); _summaryEs = null; }
    }

    // ── Startup ───────────────────────────────────────────────────────────────
    // Jobs that were running before this page was (re)loaded, and recordings
    // an earlier page left behind.
    syncJobs();
    refreshRecoveryBox();
    openLinkedEntry();
    window.addEventListener('hashchange', openLinkedEntry);
    // Coming back to this tab: another tab may have started a job, or left a
    // recording behind, in the meantime.
    document.addEventListener('visibilitychange', () => {
      if (document.hidden || currentTab !== 'transcribe') return;
      syncJobs();
      refreshRecoveryBox();
    });
