import { execFileSync } from 'node:child_process';
import type { VFile } from 'vfile';

let shallow: boolean | undefined;

function git(args: string[]): string {
  return execFileSync('git', args, { encoding: 'utf8' }).trim();
}

/**
 * `null` in a shallow clone (Vercel's default), where the boundary commit seems to touch every
 * older file; `VERCEL_DEEP_CLONE=true` on the Vercel project gives real dates.
 */
function gitLastModified(file: string): Date | null {
  try {
    shallow ??= git(['rev-parse', '--is-shallow-repository']) === 'true';
    if (shallow) return null;

    const iso = git(['log', '-1', '--format=%cI', '--', file]);
    return iso ? new Date(iso) : null;
  } catch {
    return null;
  }
}

export function remarkGitLastModified() {
  return (_tree: unknown, file: VFile) => {
    const date = gitLastModified(file.path);
    const fields = file.data.frontmatter;
    if (date && fields && typeof fields === 'object') {
      Object.assign(fields, { lastModified: date.toISOString() });
    }
  };
}
