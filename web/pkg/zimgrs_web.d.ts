/* tslint:disable */
/* eslint-disable */

/**
 * Renders an interactive HDR ramp + sharp color-bar/zone-plate test frame through
 * `zimgrs_core::process_image` and returns packed RGBA8 bytes (`width * height * 4`).
 */
export function render_demo_rgba(width: number, height: number, filter_id: number, transfer_id: number, dither_id: number, peak_nits: number): Uint8Array;

/**
 * Evaluates `samples` points along the selected transfer curve OETF on `[0.0, 1.0]`.
 */
export function transfer_curve_points(transfer_id: number, peak_nits: number, samples: number): Float32Array;

/**
 * Returns the `zimgrs-core` crate version.
 */
export function version(): string;

export type InitInput = RequestInfo | URL | Response | BufferSource | WebAssembly.Module;

export interface InitOutput {
    readonly memory: WebAssembly.Memory;
    readonly render_demo_rgba: (a: number, b: number, c: number, d: number, e: number, f: number) => [number, number];
    readonly transfer_curve_points: (a: number, b: number, c: number) => [number, number];
    readonly version: () => [number, number];
    readonly __wbindgen_externrefs: WebAssembly.Table;
    readonly __wbindgen_free: (a: number, b: number, c: number) => void;
    readonly __wbindgen_start: () => void;
}

export type SyncInitInput = BufferSource | WebAssembly.Module;

/**
 * Instantiates the given `module`, which can either be bytes or
 * a precompiled `WebAssembly.Module`.
 *
 * @param {{ module: SyncInitInput }} module - Passing `SyncInitInput` directly is deprecated.
 *
 * @returns {InitOutput}
 */
export function initSync(module: { module: SyncInitInput } | SyncInitInput): InitOutput;

/**
 * If `module_or_path` is {RequestInfo} or {URL}, makes a request and
 * for everything else, calls `WebAssembly.instantiate` directly.
 *
 * @param {{ module_or_path: InitInput | Promise<InitInput> }} module_or_path - Passing `InitInput` directly is deprecated.
 *
 * @returns {Promise<InitOutput>}
 */
export default function __wbg_init (module_or_path?: { module_or_path: InitInput | Promise<InitInput> } | InitInput | Promise<InitInput>): Promise<InitOutput>;
