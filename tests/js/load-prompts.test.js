// Builder "Load prompts" picker: the pure helpers of web/conf_builder/conf-builder-load-prompts.js.
// The file is an ES module that touches the DOM, so the pure functions are sliced out of the source and
// evaluated (same trick as workflow-config-to-array.test.js), together with the two real expansion
// helpers of conf-builder-utilities.js they call.
const test = require('node:test');
const assert = require('node:assert');
const fs = require('fs');
const path = require('path');

const dir = path.join(__dirname, '../../web/conf_builder');
const src = fs.readFileSync(path.join(dir, 'conf-builder-load-prompts.js'), 'utf8');
const utilSrc = fs.readFileSync(path.join(dir, 'conf-builder-utilities.js'), 'utf8');

function grab(source, name) {
    const re = new RegExp('(?:export )?function ' + name + '\\(');
    const m = re.exec(source);
    assert.ok(m, 'function ' + name + ' not found');
    let i = source.indexOf('{', m.index), depth = 0, j = i;
    for (; j < source.length; j++) {
        if (source[j] === '{') depth++;
        else if (source[j] === '}') { depth--; if (depth === 0) break; }
    }
    return source.slice(m.index, j + 1).replace(/^export /, '');
}

const limitMatch = /export const LOAD_PROMPTS_ADD_LIMIT = (\d+);/.exec(src);
assert.ok(limitMatch, 'LOAD_PROMPTS_ADD_LIMIT not found');
const code = [
    'const LOAD_PROMPTS_ADD_LIMIT = ' + limitMatch[1] + ';',
    ...['recursiveCartesian', 'recursiveCount', 'countPromptCombinations', 'expandPromptPreview'].map(n => grab(utilSrc, n)),
    ...['sourceGroups', 'formatPromptCount', 'describeSource', 'buildLoadedGroups', 'matchesFilter'].map(n => grab(src, n)),
].join('\n');
const api = new Function(code + '\nreturn { sourceGroups, formatPromptCount, describeSource, buildLoadedGroups, matchesFilter, LOAD_PROMPTS_ADD_LIMIT };')();
const { sourceGroups, formatPromptCount, describeSource, buildLoadedGroups, matchesFilter, LOAD_PROMPTS_ADD_LIMIT } = api;

const rows = (...texts) => texts.map(text => ({ text, images: 0, favorites: 0 }));
const all = (source) => new Set(source.prompts.map((_, i) => i));

const structured = {
    kind: 'global', positive_groups: [['a cat', 'a dog'], ['in space', 'at sea']], negative: 'blurry',
    prompts: rows('a cat, in space', 'a cat, at sea', 'a dog, in space', 'a dog, at sea'), total: 4, truncated: false,
};
const images = { kind: 'images', positive_groups: null, negative: '', prompts: rows('p1', 'p2', 'p3'), total: 3, truncated: false };

test('replace with everything selected keeps the recorded group structure', () => {
    const r = buildLoadedGroups([['old']], structured, all(structured), 'replace');
    assert.deepStrictEqual(r.groups, [['a cat', 'a dog'], ['in space', 'at sea']]);
    assert.strictEqual(r.count, 4);
    assert.strictEqual(r.kept, 0);
    assert.notStrictEqual(r.groups, structured.positive_groups, 'a copy, not the payload object');
    r.groups[0].push('mutated');
    assert.deepStrictEqual(structured.positive_groups[0], ['a cat', 'a dog']);
});

test('a truncated structure still loads whole when everything listed is selected', () => {
    const big = { ...structured, total: 1e12, truncated: true };
    const r = buildLoadedGroups([], big, all(big), 'replace');
    assert.deepStrictEqual(r.groups, structured.positive_groups);
    assert.strictEqual(r.count, 1e12);
});

test('a truncated image list reports the prompts it really loads, not the run total', () => {
    const cut = { ...images, total: 9000, truncated: true };
    const r = buildLoadedGroups([], cut, all(cut), 'replace');
    assert.deepStrictEqual(r.groups, [['p1', 'p2', 'p3']]);
    assert.strictEqual(r.count, 3);
});

test('replace with a partial selection loads one flat group of the picked prompts, in order', () => {
    const r = buildLoadedGroups([['old']], structured, new Set([3, 0]), 'replace');
    assert.deepStrictEqual(r.groups, [['a cat, in space', 'a dog, at sea']]);
    assert.strictEqual(r.count, 2);
});

test('an images source loads its listed prompts as one group', () => {
    assert.deepStrictEqual(sourceGroups(images), [['p1', 'p2', 'p3']]);
    assert.deepStrictEqual(buildLoadedGroups([], images, all(images), 'replace').groups, [['p1', 'p2', 'p3']]);
});

test('nothing selected is an error, never an empty load', () => {
    assert.ok(buildLoadedGroups([['old']], structured, new Set(), 'replace').error);
    assert.ok(buildLoadedGroups([['old']], structured, new Set(), 'add').error);
});

test('add appends to a single current group and skips duplicates', () => {
    const r = buildLoadedGroups([['p2', 'mine']], images, all(images), 'add');
    assert.deepStrictEqual(r.groups, [['p2', 'mine', 'p1', 'p3']]);
    assert.strictEqual(r.kept, 2);
    assert.strictEqual(r.added, 2);
    assert.strictEqual(r.count, 4);
    assert.strictEqual(r.flattened, false);
});

test('add writes multi-group current prompts out as their expanded list', () => {
    const r = buildLoadedGroups([['a', 'b'], ['1', '2']], images, new Set([0]), 'add');
    assert.deepStrictEqual(r.groups, [['a, 1', 'a, 2', 'b, 1', 'b, 2', 'p1']]);
    assert.strictEqual(r.kept, 4);
    assert.strictEqual(r.added, 1);
    assert.strictEqual(r.flattened, true);
});

test('add to empty or blank current prompts behaves like replace (structure kept)', () => {
    for (const current of [[], undefined, null, [['']], [['  ']]]) {
        const r = buildLoadedGroups(current, structured, all(structured), 'add');
        assert.deepStrictEqual(r.groups, structured.positive_groups, JSON.stringify(current));
        assert.strictEqual(r.kept, 0);
    }
});

test('add refuses to expand a huge current product', () => {
    const current = Array.from({ length: 6 }, () => ['a', 'b', 'c', 'd', 'e', 'f', 'g', 'h', 'i', 'j']); // 1e6
    const r = buildLoadedGroups(current, images, all(images), 'add');
    assert.match(r.error, /too many/);
    assert.strictEqual(r.groups, undefined);
    assert.ok(LOAD_PROMPTS_ADD_LIMIT >= 1000);
});

test('duplicate texts inside the selection are added once', () => {
    const dup = { kind: 'images', positive_groups: null, prompts: rows('x', 'x', 'y'), total: 3 };
    const r = buildLoadedGroups([['z']], dup, all(dup), 'add');
    assert.deepStrictEqual(r.groups, [['z', 'x', 'y']]);
    assert.strictEqual(r.added, 2);
});

test('source labels', () => {
    assert.deepStrictEqual(describeSource({ kind: 'global', total: 12, configs: [1, 2, 3] }),
        { title: 'Global prompts', detail: '12 prompts · used by configs 1, 2, 3' });
    assert.deepStrictEqual(describeSource({ kind: 'custom', total: 1, configs: [2] }),
        { title: 'Custom prompts', detail: '1 prompt · config 2' });
    assert.deepStrictEqual(describeSource({ kind: 'custom', total: 4, configs: [1, 2, 3, 4], config_names: ['A', 'B', 'C', 'D'] }),
        { title: 'Custom prompts', detail: '4 prompts · A, B, C +1 more' });
    assert.strictEqual(describeSource({ kind: 'global', total: 2, configs: [1, 2, 3, 4, 5, 6, 7] }).detail, '2 prompts · used by 7 configs');
    assert.strictEqual(describeSource({ kind: 'node', total: 1 }).title, 'Generator node inputs');
    assert.strictEqual(describeSource({ kind: 'images', total: 1234 }).detail, '1,234 prompts · one per distinct image prompt');
    assert.strictEqual(describeSource({ kind: 'global', total: 5 }).detail, '5 prompts');
});

test('counts stay readable when nested groups multiply', () => {
    assert.strictEqual(formatPromptCount(0), '0');
    assert.strictEqual(formatPromptCount(5000), '5,000');
    assert.strictEqual(formatPromptCount(2.44e12), '2.4e+12');
    assert.strictEqual(formatPromptCount(undefined), '0');
});

test('filter: every word must appear, case-insensitive', () => {
    assert.ok(matchesFilter('A Cat in Space', ''));
    assert.ok(matchesFilter('A Cat in Space', 'cat  SPACE'));
    assert.ok(!matchesFilter('A Cat in Space', 'cat dog'));
    assert.ok(matchesFilter('', '   '));
    assert.ok(!matchesFilter(null, 'x'));
});
