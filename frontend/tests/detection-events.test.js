const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const test = require('node:test');
const vm = require('node:vm');

const helperSource = fs.readFileSync(
  path.join(__dirname, '..', 'public', 'detection-events.js'),
  'utf8',
);

function createHarness(responseOrError) {
  const states = [];
  let stateIndex = 0;
  let effect;
  const requestedUrls = [];
  const React = {
    useState(initialValue) {
      const currentIndex = stateIndex;
      stateIndex += 1;
      if (!(currentIndex in states)) states[currentIndex] = initialValue;
      return [
        states[currentIndex],
        (nextValue) => {
          states[currentIndex] = nextValue;
        },
      ];
    },
    useEffect(callback) {
      effect = callback;
    },
  };
  const context = {
    React,
    Date,
    Intl,
    Number,
    console: { error() {} },
    window: {
      smartLaneSession: {
        async authenticatedFetch(url) {
          requestedUrls.push(url);
          if (responseOrError instanceof Error) throw responseOrError;
          return responseOrError;
        },
      },
      setTimeout() {
        return 1;
      },
      clearTimeout() {},
    },
  };

  vm.runInNewContext(helperSource, context);

  return {
    requestedUrls,
    api: context.window.smartLaneDetectionEvents,
    render(intervalMs) {
      stateIndex = 0;
      return context.window.smartLaneDetectionEvents.useRecentDetections(intervalMs);
    },
    runEffect() {
      return effect();
    },
  };
}

function jsonResponse(body, { ok = true, status = 200 } = {}) {
  return {
    ok,
    status,
    async json() {
      return body;
    },
  };
}

test('recent detections helper uses the authenticated endpoint and accepts ten rows', async () => {
  const rows = Array.from({ length: 10 }, (_, index) => ({ identity_id: String(index) }));
  const harness = createHarness(jsonResponse(rows));

  assert.deepEqual(await harness.api.loadRecent(), rows);
  assert.deepEqual(harness.requestedUrls, ['/api/v1/detection-events/recent']);
});

test('recent detections helper rejects more than ten returned identities', async () => {
  const harness = createHarness(jsonResponse(
    Array.from({ length: 11 }, (_, index) => ({ identity_id: String(index) })),
  ));

  await assert.rejects(harness.api.loadRecent(), /response is invalid/);
});

test('recent detections hook exposes loading then loaded state', async () => {
  const rows = [{ identity_id: 'passage:one' }];
  const harness = createHarness(jsonResponse(rows));

  const initialState = harness.render();
  assert.equal(initialState.detections.length, 0);
  assert.equal(initialState.loading, true);
  assert.equal(initialState.error, '');
  const cleanup = harness.runEffect();
  await new Promise((resolve) => setTimeout(resolve, 0));

  const loadedState = harness.render();
  assert.deepEqual(loadedState.detections, rows);
  assert.equal(loadedState.loading, false);
  assert.equal(loadedState.error, '');
  cleanup();
});

test('recent detections hook exposes fetch errors and supports an empty result', async () => {
  const failingHarness = createHarness(
    jsonResponse({ detail: 'Detection store unavailable.' }, { ok: false, status: 503 }),
  );
  failingHarness.render();
  const cleanupFailed = failingHarness.runEffect();
  await new Promise((resolve) => setTimeout(resolve, 0));
  assert.equal(failingHarness.render().error, 'Detection store unavailable.');
  cleanupFailed();

  const emptyHarness = createHarness(jsonResponse([]));
  emptyHarness.render();
  const cleanupEmpty = emptyHarness.runEffect();
  await new Promise((resolve) => setTimeout(resolve, 0));
  const emptyState = emptyHarness.render();
  assert.equal(emptyState.detections.length, 0);
  assert.equal(emptyState.loading, false);
  assert.equal(emptyState.error, '');
  cleanupEmpty();
});

test('dashboard, reports, and live control all use the shared detection feed', () => {
  for (const page of ['dashboard.html', 'reports.html', 'live-control.html']) {
    const source = fs.readFileSync(
      path.join(__dirname, '..', 'public', page),
      'utf8',
    );
    assert.match(source, /<script src="\/detection-events\.js"><\/script>/);
    assert.match(source, /useRecentDetections/);
  }
});

test('detection timestamps are formatted in Manila time', () => {
  const harness = createHarness(jsonResponse([]));

  assert.equal(
    harness.api.formatTime('2026-12-01T08:30:00Z'),
    '16:30:00',
  );
});
