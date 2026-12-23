import crypto from 'node:crypto';
import fs from 'node:fs';
import fsp from 'node:fs/promises';
import path from 'node:path';

/**
 * Compute hex SHA-256 of a file using streaming reads.
 */
export function sha256File(filePath) {
  return new Promise((resolve, reject) => {
    const hash = crypto.createHash('sha256');
    const stream = fs.createReadStream(filePath);
    stream.on('error', reject);
    stream.on('data', (chunk) => hash.update(chunk));
    stream.on('end', () => resolve(hash.digest('hex')));
  });
}

/**
 * Read and parse policy.json from a bundle directory.
 */
export async function readBundlePolicy(bundleDir) {
  const policyPath = path.join(bundleDir, 'policy.json');
  const raw = await fsp.readFile(policyPath, 'utf8');
  return JSON.parse(raw);
}

/**
 * Verify SHA-256 digests of declared bundle artifacts in `policy.files`.
 */
export async function verifyBundleFiles(bundleDir, policy, keys) {
  const files = policy?.files;
  if (!files || typeof files !== 'object') {
    throw new Error(`Invalid bundle policy.json in ${bundleDir}: missing "files" map`);
  }
  const targetKeys = keys ?? Object.keys(files);
  const checked = [];
  for (const key of targetKeys) {
    const entry = files[key];
    if (!entry?.filename || !entry?.sha256) {
      throw new Error(`Bundle policy entry "${key}" is missing filename or sha256`);
    }
    const fullPath = path.join(bundleDir, entry.filename);
    const actual = await sha256File(fullPath);
    if (actual.toLowerCase() !== String(entry.sha256).toLowerCase()) {
      throw new Error(
        `SHA-256 mismatch for ${entry.filename}: expected ${entry.sha256}, got ${actual}`,
      );
    }
    checked.push({ key, filename: entry.filename, sha256: actual });
  }
  return { ok: true, checked };
}
