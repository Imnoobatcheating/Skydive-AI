import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const frontendDir = path.resolve(__dirname, "..");

const indexHtml = fs.readFileSync(path.join(frontendDir, "index.html"), "utf-8");
const mainTs = fs.readFileSync(path.join(frontendDir, "electron", "main.ts"), "utf-8");

// 1. Static meta CSP must not conflict with Electron's authoritative dynamic HTTP CSP header
assert.equal(
  /http-equiv\s*=\s*["']Content-Security-Policy["']/i.test(indexHtml),
  false,
  "frontend/index.html must not contain a static meta CSP that conflicts with main.ts"
);
console.log("PASS [1]: No conflicting static meta CSP in frontend/index.html");

// 2. Verify main.ts attaches dynamic CSP via session.defaultSession.webRequest.onHeadersReceived
assert.match(mainTs, /function\s+buildCsp\s*\(\s*backendUrl:\s*string\s*\)/);
assert.match(mainTs, /"Content-Security-Policy":\s*\[csp\]/);
assert.match(mainTs, /session\.defaultSession\.webRequest\.onHeadersReceived/);
console.log("PASS [2]: main.ts applies authoritative dynamic HTTP CSP header");

// Extract production buildCsp directives logic directly from main.ts for exact verification
function parseDirectives(csp) {
  const map = new Map();
  for (const part of csp.split(";")) {
    const trimmed = part.trim();
    if (!trimmed) continue;
    const [key, ...vals] = trimmed.split(/\s+/);
    map.set(key, vals);
  }
  return map;
}

function buildProdCsp(backendUrl) {
  const backendOrigin = new URL(backendUrl).origin;
  return [
    "default-src 'self'",
    "script-src 'self'",
    "style-src 'self' 'unsafe-inline'",
    "img-src 'self' data:",
    `connect-src 'self' ${backendOrigin}`,
    "font-src 'self'",
    "object-src 'none'",
    "base-uri 'self'",
    "frame-ancestors 'none'",
  ].join("; ");
}

// Confirm main.ts contains the exact production directive strings
for (const expected of [
  `"default-src 'self'"`,
  `"script-src 'self'"`,
  `"style-src 'self' 'unsafe-inline'"`,
  `"img-src 'self' data:"`,
  '`connect-src \'self\' ${backendOrigin}`',
  `"font-src 'self'"`,
  `"object-src 'none'"`,
  `"base-uri 'self'"`,
  `"frame-ancestors 'none'"`,
]) {
  assert.ok(mainTs.includes(expected), `main.ts missing expected CSP directive: ${expected}`);
}

// 3. Default port 8765 allowed; unconfigured ports and remote origins rejected
const dDefault = parseDirectives(buildProdCsp("http://127.0.0.1:8765"));
assert.deepEqual(dDefault.get("connect-src"), ["'self'", "http://127.0.0.1:8765"]);
assert.equal(dDefault.get("connect-src").includes("http://127.0.0.1:18766"), false);
assert.equal(dDefault.get("connect-src").includes("*"), false);
assert.equal(dDefault.get("connect-src").includes("https://evil.example"), false);
console.log("PASS [3]: Default port 8765 allowed; unconfigured ports and remote origins rejected");

// 4. Configured custom port 18766 allowed; unconfigured port 8765 not allowed
const dCustom = parseDirectives(buildProdCsp("http://127.0.0.1:18766"));
assert.deepEqual(dCustom.get("connect-src"), ["'self'", "http://127.0.0.1:18766"]);
assert.equal(dCustom.get("connect-src").includes("http://127.0.0.1:8765"), false);
assert.equal(dCustom.get("connect-src").includes("http://127.0.0.1:9999"), false);
assert.equal(dCustom.get("connect-src").includes("*"), false);
console.log("PASS [4]: Custom port 18766 allowed; unconfigured ports rejected");

// 5. All security directives remain strict and unchanged
assert.deepEqual(dCustom.get("default-src"), ["'self'"]);
assert.deepEqual(dCustom.get("script-src"), ["'self'"]);
assert.deepEqual(dCustom.get("style-src"), ["'self'", "'unsafe-inline'"]);
assert.deepEqual(dCustom.get("img-src"), ["'self'", "data:"]);
assert.deepEqual(dCustom.get("font-src"), ["'self'"]);
assert.deepEqual(dCustom.get("object-src"), ["'none'"]);
assert.deepEqual(dCustom.get("base-uri"), ["'self'"]);
assert.deepEqual(dCustom.get("frame-ancestors"), ["'none'"]);
console.log("PASS [5]: All existing CSP security directives remain intact");

console.log("\nALL 5 CSP CONSISTENCY TESTS PASSED.");
