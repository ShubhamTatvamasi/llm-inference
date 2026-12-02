/* Shared visualization utilities, including the browser-scheduling contract that keeps long
   chapters from running every animation while their diagrams are off screen. */
import { describe, test } from 'node:test';
import assert from 'node:assert/strict';

import { clamp, ease, fmt, lerp, rafLoop, rng } from '../src/lib/viz.ts';

describe('visualization formatting and maths', () => {
  test('byte and duration formatting use the documented units', () => {
    assert.equal(fmt.bytes(0), '0 B');
    assert.equal(fmt.bytes(1024), '1.0 KiB');
    assert.equal(fmt.bytes(1024 ** 2, 2), '1.00 MiB');
    assert.equal(fmt.ms(9.94), '9.9 ms');
    assert.equal(fmt.ms(1000), '1.00 s');
  });

  test('interpolation, easing and clamping stay bounded', () => {
    assert.equal(clamp(12, 0, 10), 10);
    assert.equal(clamp(-1, 0, 10), 0);
    assert.equal(lerp(10, 20, 0.25), 12.5);
    assert.equal(ease(0), 0);
    assert.equal(ease(0.5), 0.5);
    assert.equal(ease(1), 1);
  });

  test('seeded simulations are reproducible and produce fractions', () => {
    const a = rng(123); const b = rng(123);
    const values = Array.from({ length: 20 }, () => a());
    assert.deepEqual(values, Array.from({ length: 20 }, () => b()));
    assert.ok(values.every((v) => v >= 0 && v < 1));
    assert.equal(new Set(values).size, values.length);
  });
});

describe('rafLoop scheduling', () => {
  test('schedules frames only while visible, running and in a visible document', () => {
    const names = ['document', 'IntersectionObserver', 'requestAnimationFrame', 'cancelAnimationFrame'];
    const originals = new Map(names.map((name) => [name, Object.getOwnPropertyDescriptor(globalThis, name)]));
    const callbacks = new Map(); const listeners = new Set(); const frames = [];
    let nextId = 0; let observer;
    try {
      globalThis.document = {
        hidden: false,
        addEventListener(name, fn) { if (name === 'visibilitychange') listeners.add(fn); },
        removeEventListener(name, fn) { if (name === 'visibilitychange') listeners.delete(fn); },
      };
      globalThis.requestAnimationFrame = (fn) => { callbacks.set(++nextId, fn); return nextId; };
      globalThis.cancelAnimationFrame = (id) => callbacks.delete(id);
      globalThis.IntersectionObserver = class {
        constructor(fn) { this.fn = fn; this.disconnected = false; observer = this; }
        observe() {}
        disconnect() { this.disconnected = true; }
      };

      let pauseNext = false;
      const control = rafLoop({}, (dt, total) => {
        frames.push([dt, total]);
        if (pauseNext) { pauseNext = false; control.pause(); }
      });
      const runFrame = (now) => {
        assert.equal(callbacks.size, 1);
        const [[id, fn]] = callbacks; callbacks.delete(id); fn(now);
      };

      assert.equal(callbacks.size, 0, 'nothing runs before intersection');
      observer.fn([{ isIntersecting: true }]);
      assert.equal(callbacks.size, 1);
      runFrame(1000); runFrame(2000);
      assert.deepEqual(frames, [[0, 0], [0.05, 0.05]], 'large gaps are clamped');

      observer.fn([{ isIntersecting: false }]);
      assert.equal(callbacks.size, 0, 'off-screen work is cancelled');
      observer.fn([{ isIntersecting: true }]);
      globalThis.document.hidden = true;
      for (const fn of listeners) fn();
      assert.equal(callbacks.size, 0, 'hidden tabs do no work');
      globalThis.document.hidden = false;
      for (const fn of listeners) fn();
      assert.equal(callbacks.size, 1, 'visible tabs resume');

      pauseNext = true; runFrame(3000);
      assert.equal(control.running, false);
      assert.equal(callbacks.size, 0, 'pausing inside a frame cannot schedule another frame');
      control.resume(); assert.equal(callbacks.size, 1);
      control.pause(); assert.equal(callbacks.size, 0);
      control.resume(); assert.equal(callbacks.size, 1);

      control.stop();
      assert.equal(callbacks.size, 0);
      assert.equal(observer.disconnected, true);
      assert.equal(listeners.size, 0);
    } finally {
      for (const [name, descriptor] of originals) {
        if (descriptor) Object.defineProperty(globalThis, name, descriptor);
        else delete globalThis[name];
      }
    }
  });
});
