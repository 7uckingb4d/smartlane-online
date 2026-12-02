const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const test = require('node:test');
const vm = require('node:vm');

const helperSource = fs.readFileSync(
  path.join(__dirname, '..', 'public', 'report-stats.js'),
  'utf8',
);
const context = { window: {}, React: {}, URLSearchParams };
vm.runInNewContext(helperSource, context);

test('average-wait chart aligns wait data with traffic hours and scales dynamically', () => {
  const chart = context.window.smartLaneReportStats.buildWaitChart({
    hourly: [{ hour: '09:00' }, { hour: '10:00' }],
    hourly_wait: [
      { hour: '09:00', average_seconds: 12.5 },
      { hour: '11:00', average_seconds: 22 },
    ],
  });

  assert.deepEqual(
    JSON.parse(JSON.stringify(chart.hourly)),
    [
      { hour: '09:00', seconds: 12.5 },
      { hour: '10:00', seconds: null },
      { hour: '11:00', seconds: 22 },
    ],
  );
  assert.equal(chart.axisMax, 25);
  assert.equal(chart.hasData, true);
});

test('average-wait chart reports empty measurements without sample values', () => {
  const chart = context.window.smartLaneReportStats.buildWaitChart({
    hourly: [{ hour: '08:00' }],
    hourly_wait: [],
  });

  assert.equal(chart.hourly[0].seconds, null);
  assert.equal(chart.axisMax, 5);
  assert.equal(chart.hasData, false);
});
