// Reproduce the static lab with a version-pinned Pyodide npm distribution
// and matching wheels verified against that distribution's lockfile.
import {readFile, writeFile, mkdir, readdir, copyFile} from "node:fs/promises";
import {createHash} from "node:crypto";
import {resolve, basename} from "node:path";
const root = resolve(import.meta.dirname,"..");
const version = "314.0.8";
const pkg = resolve(root,"node_modules/pyodide");
const out = resolve(root,"site/vendor/pyodide");
const manifest = JSON.parse(await readFile(resolve(pkg,"package.json"),"utf8"));
if (manifest.version !== version) throw new Error("Unexpected Pyodide version");
await mkdir(out,{recursive:true});
for (const file of await readdir(pkg,{withFileTypes:true})) {
  if (file.isFile() && /\.(mjs|js|wasm|zip|json|data)$/.test(file.name) && file.name !== "package.json") {
    await copyFile(resolve(pkg,file.name),resolve(out,file.name));
  }
}
await readFile(resolve(out,"pyodide.mjs"));
await readFile(resolve(out,"pyodide.asm.wasm"));
await readFile(resolve(out,"python_stdlib.zip"));
const lock = JSON.parse(await readFile(resolve(out,"pyodide-lock.json"),"utf8"));
// Pyodide documents info.version as informational; the interpreter
// performs its own exact abi_version compatibility check at load time.
// The npm package version is pinned above, and each wheel is hash-checked.
console.log("Pyodide lock metadata:", JSON.stringify(lock.info));
if (lock.info.arch !== "wasm32" || typeof lock.info.abi_version !== "string" ||
    !lock.info.abi_version) throw new Error("Invalid package lock ABI metadata");
const done = new Set();
async function install(name) {
  if (done.has(name)) return;
  done.add(name);
  const p = lock.packages[name];
  if (!p || typeof p.file_name !== "string" || p.file_name !== basename(p.file_name) ||
      !/^[a-f0-9]{64}$/.test(p.sha256)) throw new Error("Invalid package metadata: "+name);
  for (const dep of p.depends ?? []) await install(dep);
  const url = "https://cdn.jsdelivr.net/pyodide/v"+version+"/full/"+p.file_name;
  const response = await fetch(url,{signal:AbortSignal.timeout(60_000)});
  if (!response.ok) throw new Error("Failed package download: "+name);
  const buf = Buffer.from(await response.arrayBuffer());
  if (createHash("sha256").update(buf).digest("hex") !== p.sha256) throw new Error("Wheel checksum mismatch: "+name);
  await writeFile(resolve(out,p.file_name),buf);
  console.log("verified",name,p.sha256);
}
await install("numpy");
await copyFile(resolve(root,"core/target/wasm32-unknown-unknown/release/ryu_web_core.wasm"),
  resolve(root,"site/ryu_web_core.wasm"));
await copyFile(resolve(root,"core/target/simd/wasm32-unknown-unknown/release/ryu_web_core.wasm"),
  resolve(root,"site/ryu_web_core_simd.wasm"));
console.log("Ryū/Pyodide runtime assets staged (scalar + SIMD128)");
