const assert = require('node:assert/strict');
const { readFileSync, readdirSync } = require('node:fs');
const { join } = require('node:path');
const { test } = require('node:test');
const { validator } = require('@tensorloom/protocol');

const fixtures = join(__dirname, '../../../fixtures/protocol');
const schemas = join(__dirname, '../schemas');
const fixtureNames = readdirSync(fixtures).filter((file) => file.endsWith('.json')).sort();
const schemaNames = readdirSync(schemas).filter((file) => file.endsWith('.schema.json')).sort();

test('every schema has a fixture suite', () => {
  assert.deepEqual(fixtureNames, schemaNames.map((file) => file.replace('.schema.json', '.json')));
});

for (const file of fixtureNames) {
  const contract = file.replace('.json', '');
  const cases = JSON.parse(readFileSync(join(fixtures, file), 'utf8'));
  test(`${contract} covers acceptance and rejection`, () => {
    assert.ok(cases.some(({ valid }) => valid === true));
    assert.ok(cases.some(({ valid }) => valid === false));
  });
  const check = validator(contract);
  for (const { name, valid, value } of cases) {
    test(`${contract}: ${name}`, () => {
      assert.equal(check(value), valid, JSON.stringify(check.errors));
    });
  }
}
