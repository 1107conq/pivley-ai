/**
 * Slows down anyone sending messages too quickly. Counts live in this server
 * instance's memory, so this is a speed bump, not a guarantee: the README
 * explains how to add a hard limit with Vercel's firewall.
 */
export function createRateLimiter(limit: number, windowMs: number) {
  const hits = new Map<string, { count: number; resetAt: number }>();

  /** Returns 0 if allowed, or the number of seconds to wait. */
  return function check(key: string, now = Date.now()): number {
    if (hits.size > 5_000) {
      for (const [k, entry] of hits) if (entry.resetAt <= now) hits.delete(k);
    }
    const entry = hits.get(key);
    if (!entry || entry.resetAt <= now) {
      hits.set(key, { count: 1, resetAt: now + windowMs });
      return 0;
    }
    if (entry.count >= limit) return Math.ceil((entry.resetAt - now) / 1000);
    entry.count++;
    return 0;
  };
}
