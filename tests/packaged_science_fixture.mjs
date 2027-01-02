// The runtime's own adapter in front of an installed scientific engine and a fresh project store.
// Only the backend authorization service is scripted: it allows every operation of this binding.
import { execFileSync, spawn } from "node:child_process"
import fs from "node:fs"
import http from "node:http"
import path from "node:path"
import { ScienceHttp } from "../../runtime/lib/science-http.js"
import { ScienceAdapter } from "../../runtime/lib/science.js"

const [engine, directory] = process.argv.slice(2)
const binding = { projectId: "p", scientificProjectId: "s", bindingEpoch: "e" }, ownerId = "owner"
const listen = (server) => new Promise((resolve) => server.listen(0, "127.0.0.1", () => resolve(server.address().port)))
const secret = (name, value) => { const file = path.join(directory, name); fs.writeFileSync(file, value, { mode: 0o600 }); return file }

const authorization = http.createServer((req, res) => { req.resume(); res.end(JSON.stringify({ authorized: true, binding, ownerId })) })
const authorizationPort = await listen(authorization)
const probe = http.createServer(), enginePort = await listen(probe)
await new Promise((resolve) => probe.close(resolve))

const scienceServiceTokenFile = secret("service-token", "service-secret")
const launch = JSON.parse(fs.readFileSync(path.join(path.dirname(engine), "..", "launch.json"), "utf8"))
const configFile = secret("owner.json", JSON.stringify({
	...launch, binding, ownerId, projectDir: path.join(directory, "project"), placement: "local", listen: `127.0.0.1:${enginePort}`,
	serviceTokenFile: scienceServiceTokenFile, authorizationTokenFile: secret("authorization-token", "authorization-secret"),
	authorizationUrl: `http://127.0.0.1:${authorizationPort}/api/v1/scientific/authorize`, developmentProfile: true, maxRunningJobs: 1, productRetentionSeconds: 3600,
}))
execFileSync(engine, ["--config", configFile, "init"], { stdio: ["ignore", "ignore", "inherit"] })
const owner = spawn(engine, ["--config", configFile, "serve"], { stdio: ["ignore", "ignore", "inherit"] })
process.on("exit", () => owner.kill("SIGKILL"))

const scienceOwnerUrl = `http://127.0.0.1:${enginePort}`
for (const deadline = Date.now() + 30_000; ;) {
	try { if ((await fetch(`${scienceOwnerUrl}/science/capabilities`, { headers: { authorization: "Bearer service-secret" } })).ok) break } catch {}
	if (owner.exitCode !== null || Date.now() > deadline) throw new Error("The scientific engine did not start")
	await new Promise((resolve) => setTimeout(resolve, 50))
}
const adapter = await ScienceAdapter.open({ config: { projectId: "p", workspaceDir: directory, scienceBinding: binding, scienceOwnerUrl, scienceServiceTokenFile, scienceStateDir: path.join(directory, "state") } })
const router = new ScienceHttp(adapter)
const server = http.createServer((req, res) => void router.handle(req, res, new URL(req.url, "http://localhost"), "internal"))
console.log(JSON.stringify({ url: `http://127.0.0.1:${await listen(server)}/internal/science` }))
process.on("SIGTERM", () => process.exit(0))
