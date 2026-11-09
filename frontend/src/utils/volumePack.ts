import type { VolumePack } from "../types/hematom";

export async function fetchAndDecodeVolumePack(scanId: string): Promise<VolumePack> {
  const resp = await fetch(`/api/scans/${scanId}/volume`);
  if (!resp.ok) {
    throw new Error(`Gagal memuat volume MPR (${resp.status})`);
  }

  let arrayBuf: ArrayBuffer;
  if (typeof DecompressionStream !== "undefined" && resp.body) {
    const ds = new DecompressionStream("gzip");
    const decompressedStream = resp.body.pipeThrough(ds);
    arrayBuf = await new Response(decompressedStream).arrayBuffer();
  } else {
    arrayBuf = await resp.arrayBuffer();
  }

  const view = new DataView(arrayBuf);
  const headerLen = view.getUint32(0, true);
  const headerBytes = new Uint8Array(arrayBuf, 4, headerLen);
  const meta = JSON.parse(new TextDecoder("utf-8").decode(headerBytes)) as {
    shape: [number, number, number];
    spacing: [number, number, number];
  };

  const [nz, ny, nx] = meta.shape;
  const nVox = nz * ny * nx;
  let offset = 4 + headerLen;

  // Salin ke buffer ter-align untuk Int16Array
  const huBytes = arrayBuf.slice(offset, offset + nVox * 2);
  const hu = new Int16Array(huBytes);
  offset += nVox * 2;

  const mask = new Uint8Array(arrayBuf.slice(offset, offset + nVox));
  offset += nVox;

  const uncertainty = new Uint8Array(arrayBuf.slice(offset, offset + nVox));

  return {
    shape: meta.shape,
    spacing: meta.spacing,
    hu,
    mask,
    uncertainty,
  };
}
