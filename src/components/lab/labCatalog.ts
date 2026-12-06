/* Inference Lab accelerator catalog. The chapter calculators keep using the small GPUS list;
   the Lab derives its broader list directly from ACCELS so specs and prices cannot drift. */
import { ACCELS } from '../../data/accelerators';
import { isSram, nodeSize, type Accel } from '../../data/accelType';
import { toGPU, type CatalogGPU } from '../hw/hwShared';

export type LabGPU = CatalogGPU & { accelId: string };

/** A first-order BF16/FP16 peak is required: FP8/FP4-only entries do not have enough
    information to model every precision offered by the Lab. SRAM-only chips need a
    different placement model and are deliberately excluded. */
export const labEligible = (a: Accel) => !isSram(a) && a.bf16 != null && a.bf16 > 0;

const eligible = ACCELS.filter(labEligible);
const byId = new Map(eligible.map((a) => [a.id, a]));
const byCalc = new Map(eligible.filter((a) => a.calc).map((a) => [a.calc!, a]));

/** One option per catalog entry. Existing calculator/share-link ids remain canonical. */
export const LAB_GPUS: LabGPU[] = eligible.map((a) => ({
  ...toGPU(a, 1), id: a.calc ?? a.id, accelId: a.id,
}));

export function getLabAccel(id: string): Accel | undefined {
  return byId.get(id) ?? byCalc.get(id);
}

export const resolveLabGPUId = (id: string) => {
  const a = getLabAccel(id);
  return a ? a.calc ?? a.id : undefined;
};

/** Topology is recomputed for the selected TP: PCIe bridges and fabrics are not static. */
export function getLabGPU(id: string, tp = 1): LabGPU {
  const a = getLabAccel(id);
  if (!a) throw new Error(`Unknown Lab accelerator: ${id}`);
  if (!Number.isInteger(tp) || tp < 1 || tp > maxLabTP(id)) {
    throw new Error(`TP=${tp} is outside ${id}'s documented Lab scale-up domain`);
  }
  return { ...toGPU(a, tp), id: a.calc ?? a.id, accelId: a.id };
}

/** TP never crosses into an unmodelled multi-node placement. Integrated local/edge devices
    without a documented multi-device link stay at TP=1, while desktop PCIe cards and standard
    PCIe servers keep their normal 8-card host. Very large fabrics are capped at 64 because
    those are the extra Lab choices. */
export const maxLabTP = (id: string) => {
  const a = getLabAccel(id);
  if (!a) throw new Error(`Unknown Lab accelerator: ${id}`);
  const integrated = /SoC|mini-PC|module/i.test(a.form);
  if ((a.segment === 'local' || a.segment === 'edge') && integrated && (a.link?.domain ?? 1) <= 1) return 1;
  return Math.min(64, nodeSize(a));
};
