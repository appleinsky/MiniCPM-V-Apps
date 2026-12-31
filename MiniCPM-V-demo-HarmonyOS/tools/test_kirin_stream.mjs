// Run with the Node 24 runtime shipped with DevEco Studio.
// Load the actual stream without importing the device-only ArkTS APIs.
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { stripTypeScriptTypes } from 'node:module'
import { runInNewContext } from 'node:vm'

const file = new URL('../entry/src/main/ets/engine/LlamaEngine.ets', import.meta.url)
const source = readFileSync(file, 'utf8')
const start = source.indexOf('class StreamImpl implements TokenStream')
assert.ok(start >= 0)
let cancels = 0
const Stream = runInNewContext(stripTypeScriptTypes(source.slice(start)) + '\nStreamImpl', {
  nativeEngine: { mcpm47CancelGeneration() { ++cancels } }
})

const failed = new Stream(true)
const pending = [failed.next(), failed.next()]
const reason = new Error('native stream failed to start')
failed.fail(reason)
for (const next of [...pending, failed.next()]) {
  await assert.rejects(next, e => e === reason)
}

for (let i = 0; i < 1000; ++i) {
  const stream = new Stream(true)
  const first = stream.next()
  stream.appendToken('第')
  stream.appendToken('一')
  stream.finish(false)
  assert.equal((await first).value, '第')
  assert.equal((await stream.next()).value, '一')
  assert.equal((await stream.next()).done, true)
  stream.cancel()
}
assert.equal(cancels, 0)
const cancelled = new Stream(true)
const waiting = cancelled.next()
cancelled.cancel()
cancelled.finish(true)
assert.equal(cancels, 1)
assert.equal((await waiting).done, true)
console.log('PASS stream start failure, FIFO drain, cancellation and 1000 successive streams')
