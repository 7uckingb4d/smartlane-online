const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const test = require('node:test');
const vm = require('node:vm');

const sessionSource = fs.readFileSync(
  path.join(__dirname, '..', 'public', 'session.js'),
  'utf8',
);

function getReadJsonResponse() {
  const context = { window: {} };
  vm.runInNewContext(sessionSource, context);
  return context.window.smartLaneSession.readJsonResponse;
}

test('JSON response reader parses successful authentication responses', async () => {
  const readJsonResponse = getReadJsonResponse();
  const result = await readJsonResponse({
    status: 200,
    async text() {
      return '{"access_token":"token","expires_in":900}';
    },
  }, 'Sign-in API');

  assert.equal(result.access_token, 'token');
  assert.equal(result.expires_in, 900);
});

test('JSON response reader reports non-JSON API failures without leaking HTML', async () => {
  const readJsonResponse = getReadJsonResponse();

  await assert.rejects(
    readJsonResponse({
      status: 500,
      async text() {
        return '<!doctype html><title>Internal Server Error</title>';
      },
    }, 'Sign-in API'),
    /Sign-in API returned a non-JSON response \(HTTP 500\)/,
  );
});

test('JSON response reader normalizes malformed JSON parse errors', async () => {
  const readJsonResponse = getReadJsonResponse();

  await assert.rejects(
    readJsonResponse({
      status: 502,
      async text() {
        return '{invalid';
      },
    }, 'Sign-in API'),
    /Sign-in API returned a non-JSON response \(HTTP 502\)/,
  );
});
