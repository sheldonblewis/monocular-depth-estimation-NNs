/** Fetch a file, trying again a few times when the server fails. */
export async function get(url, tries = 4) {
  for (let n = 1; ; n++) {
    const reply = await fetch(url, { cache: n > 1 ? "reload" : "default" }).catch(() => null);
    if (reply?.ok) return reply;
    if (n === tries) throw new Error(`${url} did not load`);
    await new Promise((done) => setTimeout(done, 800 * n));
  }
}
