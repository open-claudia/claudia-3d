// Names for what she can do: moves, moods, held poses, markers inside clips and camera views. Plain data, so tests can import it in Node.
export const MOVES = { idle: 'Stand', walk: 'Walk', dance: 'Dance', charleston: 'Charleston', talk: 'Chat', wave: 'Wave', bow: 'Bow' };
export const ALIASES = { stand: 'idle', chat: 'talk' };   // a move's button name works wherever its clip name does

const both = (k, v) => ({ [k + '_L']: v, [k + '_R']: v });
export const MOODS = {
  Calm: { ...both('mouthSmile', .36), ...both('cheekSquint', .22), ...both('mouthDimple', .12), ...both('eyeSquint', .06), ...both('browInnerUp', .14), ...both('eyeWide', .1) },
  Warm: { ...both('mouthSmile', .5), ...both('cheekSquint', .35), ...both('eyeSquint', .22) },
  Amused: { mouthSmile_L: .62, mouthSmile_R: .2, ...both('eyeSquint', .3), browOuterUp_L: .35, mouthDimple_L: .4 },
  Laughing: { ...both('mouthSmile', .7), jawOpen: .34, ...both('cheekSquint', .7), ...both('eyeSquint', .6), ...both('mouthUpperUp', .28) },
  Doubtful: { browDown_L: 1, browOuterUp_R: 1, browInnerUp_R: .4, eyeSquint_L: .6, mouthLeft: .45, mouthFrown_R: .35, ...both('mouthPress', .3) },
  Surprised: { ...both('browOuterUp', .8), ...both('browInnerUp', .8), ...both('eyeWide', .6), jawOpen: .28, mouthFunnel: .35 },
  Sad: { ...both('browInnerUp', 1), ...both('mouthFrown', .75), ...both('eyeLookDown', .25), mouthShrugLower: .35 },
  Fierce: { ...both('browDown', 1.15), ...both('eyeSquint', .55), ...both('noseSneer', .75), ...both('mouthPress', .5), ...both('mouthFrown', .2) },
};

// Held poses: joint angles in degrees (x, y, z) from the rest pose. Bones left out are at rest.
const shrug = { clavL: [0, 0, 18], clavR: [0, 0, -18], armL: [0, 0, -18], armR: [0, 0, 18] };   // the arms stay down while the shoulders rise
export const POSES = {
  rest: {},
  turned: { neck: [0, 17, 0], head: [0, 23, 0], ...shrug },
  shrug,
  'arms-up': { clavL: [0, 0, 16], clavR: [0, 0, -16], armL: [0, 0, 112], armR: [0, 0, -112], foreL: [0, 0, 14], foreR: [0, 0, -14] },
};

// Markers are found in the motion itself, so retiming or recutting a clip moves them with it. Every clip has "start",
// and a clip that ends has "end". ['low'|'high', bones] is the moment the lowest or highest of those bones peaks;
// ['back', name, bones] is the first moment after marker `name` when the bones have come half way back up.
export const MARKERS = {
  idle: { rest: 0 },
  wave: { raised: ['high', ['handL', 'handR']] },
  bow: { deepest: ['low', ['head']], rise: ['back', 'deepest', ['head']] },
};

// degrees round from the front, towards her left; metres above the point looked at
export const VIEWS = { front: [0, 0], 'three-quarter': [45, 0], side: [90, 0], back: [180, 0], 'over-left-shoulder': [145, .6] };
