// Run after the locked Windows x64 launcher build; does not install dependencies.
import { execFileSync } from "node:child_process";
import { readFileSync, readdirSync, writeFileSync } from "node:fs";
import { dirname, join, relative, resolve } from "node:path";

const [, , inventoryPath, launcherRoot] = process.argv;
if (!inventoryPath || !launcherRoot) {
  console.error("usage: dependency-inventory.mjs <outputPath> <launcherRoot>");
  process.exit(1);
}

const root = resolve(launcherRoot);
const target = "x86_64-pc-windows-msvc";
const noticesPath = join(dirname(inventoryPath), "launcher-dependency-notices.txt");
const readJson = (file) => JSON.parse(readFileSync(file, "utf8"));
const compare = (a, b) => a < b ? -1 : a > b ? 1 : 0;
const licenseName = /^(?:licen[cs]es?|copying|unlicense)(?:$|[._ -])/i;
const noticeName = /^(?:copyright|notices?|patents|third[-_ ]?party(?:[-_ ]?(?:licen[cs]es?|notices?))?)(?:$|[._ -])/i;

function licenseFiles(dir, declared) {
  const declaredPath = declared && relative(dir, resolve(dir, declared));
  const paths = new Set(declaredPath ? [declaredPath] : []);
  for (const entry of readdirSync(dir, { withFileTypes: true })) {
    const name = entry.name;
    if (!licenseName.test(name) && !noticeName.test(name)) continue;
    if (entry.isFile()) paths.add(name);
    if (entry.isDirectory()) {
      // Some archives use LICENSES/ and store one file per SPDX identifier.
      const subdir = join(dir, name);
      for (const file of readdirSync(subdir, { withFileTypes: true })) {
        if (file.isFile()) paths.add(join(name, file.name));
      }
    }
  }

  return [...paths].sort(compare).map((name) => {
    const text = readFileSync(resolve(dir, name), "utf8");
    if (!text.trim()) throw new Error(`Empty license or notice file: ${join(dir, name)}`);
    return { name: name.replaceAll("\\", "/"), text, license: licenseName.test(name) || name === declaredPath };
  });
}

function npmLicense(pkg) {
  const identifiers = (pkg.licenses ?? [pkg.license])
    .map((license) => typeof license === "string" ? license : license?.type)
    .filter(Boolean);
  return identifiers.join(" OR ");
}

function npmDependencies() {
  const lock = readJson(join(root, "package-lock.json"));
  const packages = [];
  for (const [path, locked] of Object.entries(lock.packages).sort(([a], [b]) => compare(a, b))) {
    if (!path) continue;
    const dir = join(root, path);
    let pkg;
    try {
      pkg = readJson(join(dir, "package.json"));
    } catch (error) {
      // npm ci skips optional packages for other operating systems/architectures.
      if (error.code !== "ENOENT" || !locked.optional) throw error;
      packages.push({
        id: `${path}@${locked.version}`,
        license: npmLicense(locked) || "(not recorded in lockfile)",
        scope: "optional, not installed",
        files: [],
      });
      continue;
    }

    const id = `${pkg.name}@${pkg.version}`;
    const lockedName = locked.name ?? path.split("node_modules/").at(-1);
    if (pkg.name !== lockedName || pkg.version !== locked.version) {
      throw new Error(`${path}: expected ${lockedName}@${locked.version}, found ${id}; run npm ci`);
    }

    const license = npmLicense(pkg);
    const declared = /^SEE LICENSE IN (.+)$/i.exec(license)?.[1];
    const files = licenseFiles(dir, declared);
    // Tailwind ships CSS and Vite emits browser helpers despite being devDependencies.
    const buildOnly = locked.dev && pkg.name !== "tailwindcss" && pkg.name !== "vite";
    if (!buildOnly && !files.some((file) => file.license)) {
      throw new Error(`npm ${id} is missing its license text`);
    }
    packages.push({
      id, license: license || "(see supplied license files)", location: path,
      scope: buildOnly ? "build/test dependency" : "frontend or browser build output", files,
    });
  }
  return packages;
}

const webview2License = `MIT License

Copyright (c) 2021 Bill Avery

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
`;

// These exact crate archives omit the upstream text. For alloc-stdlib the
// parent project's BSD notice matches the installed sibling crate byte for
// byte in content; selectors uses the same standard MPL-2.0 text as cssparser.
function crateLicense(id, crates) {
  switch (id) {
    case "alloc-stdlib@0.3.0":
      return crates.get("alloc-no-stdlib@3.0.0")?.find((file) => file.name === "LICENSE");
    case "selectors@0.41.0":
      return crates.get("cssparser@0.38.0")?.find((file) => file.name === "LICENSE");
    // LICENSE at edc2caf886175ccaebe86078c9cfe1ae2a187328 and
    // dffa41a8a46d3f5565eefbff2de57d38d399f158 of wravery/webview2-rs.
    case "webview2-com@0.39.1":
    case "webview2-com-macros@0.8.1":
    case "webview2-com-sys@0.39.1":
      return { name: "LICENSE (webview2-rs)", text: webview2License };
  }
}

function cargoDependencies() {
  // Let Cargo resolve the real package paths (including custom CARGO_HOME)
  // and validate the lockfile. Offline mode avoids fetching unrelated targets.
  const cwd = join(root, "src-tauri");
  const metadata = JSON.parse(execFileSync("cargo", [
    "metadata", "--locked", "--offline", "--format-version", "1",
    "--filter-platform", target,
  ], { cwd, encoding: "utf8", maxBuffer: 16 * 1024 * 1024 }));
  const nodes = new Map(metadata.resolve.nodes.map((node) => [node.id, node]));
  const reachable = new Set([metadata.resolve.root]);
  for (const id of reachable) {
    for (const dep of nodes.get(id).deps) {
      // Include build scripts and proc macros: they may emit embedded code.
      if (dep.dep_kinds.some(({ kind }) => kind !== "dev")) reachable.add(dep.pkg);
    }
  }
  reachable.delete(metadata.resolve.root);

  const packages = metadata.packages.filter((pkg) => reachable.has(pkg.id))
    .sort((a, b) => compare(a.id, b.id))
    .map((pkg) => ({
      id: `${pkg.name}@${pkg.version}`,
      license: pkg.license || "(see declared license file)",
      source: pkg.source === "registry+https://github.com/rust-lang/crates.io-index"
        ? `https://crates.io/api/v1/crates/${pkg.name}/${pkg.version}/download` : pkg.source,
      files: licenseFiles(dirname(pkg.manifest_path), pkg.license_file),
    }));
  const filesById = new Map(packages.map((pkg) => [pkg.id, pkg.files]));
  for (const pkg of packages) {
    if (pkg.files.some((file) => file.license)) continue;
    const upstream = crateLicense(pkg.id, filesById);
    if (!upstream) throw new Error(`Rust crate ${pkg.id} is missing its license text`);
    pkg.files.push(upstream);
  }
  return packages;
}

const inventory = [
  "SludgeMu launcher dependency inventory",
  "License and notice texts: launcher-dependency-notices.txt",
  "Information about other bundled components: THIRD_PARTY_LAUNCHER.md",
];
const notices = [
  "SludgeMu launcher dependency licenses and notices",
  "Version and license index: launcher-dependency-inventory.txt",
];
for (const [heading, packages] of [
  ["npm (package-lock.json; includes build dependencies)", npmDependencies()],
  [`Rust crates (Cargo.lock; ${target}; includes build dependencies)`, cargoDependencies()],
]) {
  inventory.push("", `== ${heading} ==`);
  notices.push("", `== ${heading} ==`);
  for (const { id, license, scope, location, source, files } of packages) {
    inventory.push(`${id}  ${license}${scope ? `  [${scope}]` : ""}`);
    if (location) inventory.push(`  ${location}`);
    if (source) inventory.push(`  Source: ${source}`);
    if (!files.length) continue;
    notices.push("", `---- ${id} — ${license} ----`);
    if (source) notices.push(`Source: ${source}`);
    for (const { name, text } of files) notices.push("", `--- ${name} ---`, text);
  }
}

writeFileSync(inventoryPath, `${inventory.join("\n")}\n`, "utf8");
writeFileSync(noticesPath, `${notices.join("\n")}\n`, "utf8");
