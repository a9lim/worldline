// ─── Reference Pages ───
// Extended content for each physics concept, shown via Shift+click on info buttons.
//
// The prose lives in strings-reference.js; this resolves each concept's title and body.

import { t } from './strings.js';

const REF_KEYS = [
    'gravity', 'coulomb', 'frames', 'lensing', 'radiation',
    'nearzone', 'blackhole', 'kugelblitz', 'yukawa', 'dilaton', 'higgs',
    'expansion', 'barneshut', 'collision', 'boundary',
    'topology', 'external', 'spin', 'charge', 'energy', 'pion',
    'fieldExcitation', 'fieldDamping', 'conserved',
];

const _entry = (key) => ({ title: t('ref.' + key + '.title'), body: t('ref.' + key + '.body') });

const _registry = {};
for (let i = 0; i < REF_KEYS.length; i++) _registry[REF_KEYS[i]] = _entry(REF_KEYS[i]);

// Near-zone gravity, magnetism, gravitomagnetism and spin–orbit come with Relativity and have no
// switches of their own, so their pages follow Relativity's on one page.
const WITH_RELATIVITY = ['nearzone', 'magnetic', 'gravitomag', 'spinorbit'];
_registry.relativity = {
    title: t('ref.relativity.title'),
    body: t('ref.relativity.body') + WITH_RELATIVITY.map((k) =>
        `<h3>${t('ref.' + k + '.title')}</h3>` + t('ref.' + k + '.body')).join(''),
};

export const REFERENCE = _registry;
