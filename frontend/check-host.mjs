// The Vercel build has no local API or Vite development proxy.
const url = process.env.VITE_API_BASE_URL?.trim()
if (!url || !URL.canParse(url)) throw Error('Set VITE_API_BASE_URL to the public HTTPS backend origin.')
const api = new URL(url)
if (api.protocol !== 'https:' || api.origin !== url.replace(/\/$/, '') ||
    ['localhost', '127.0.0.1', '[::1]'].includes(api.hostname)) {
  throw Error('Use an HTTPS origin only, without credentials, paths, query strings or /v2.')
}
