// Run with Node's built-in test runner. No browser, packages, or server needed.
const test = require('node:test')
const assert = require('node:assert/strict')
const fs = require('node:fs')
const path = require('node:path')
const vm = require('node:vm')

const html = fs.readFileSync(path.join(__dirname, '../docs/index.html'), 'utf8')
const data = JSON.parse(html.match(/<script id="scalars" type="application\/json">(.*?)<\/script>/s)[1])
const script = html.match(/<script>(.*?)<\/script>/s)[1]
new vm.Script(script) // Syntax-check the entire report.
const helpers = script.slice(script.indexOf('function movingAverage'), script.indexOf('function showReport'))
const {compare, movingAverage, nearest} = vm.runInNewContext(helpers+';({compare, movingAverage, nearest})')

test('published series match the reference run', () => {
  assert.equal(data.reward.length, 9766)
  assert.deepEqual(data.reward.at(-1), [10000384, 352.279999])
  assert.equal(Math.max(...data.reward.map(([,v]) => v)).toFixed(2), '360.08')
  for (const points of Object.values(data)) {
    assert(points.every(([s,v],i) => (!i || points[i-1][0]<s) && Number.isFinite(v)))
  }
})

test('moving average uses only available history and lookup handles uneven timestamps', () => {
  const series = [[1, 5], [9, 7], [10, 11]]
  const averages = movingAverage(series, 2)
  assert.equal(averages[0][1], 5)
  assert.equal(averages[2][1], 9)
  assert.equal(nearest(series, -1), 0)
  assert.equal(nearest(series, 8), 1)
  assert.equal(nearest(series, 15), 2)
})

function sample() {
  return {
    schema:'breakout-evaluation-v1', environment:'BreakoutNoFrameskip-v4',
    seed:7, num_episodes:2, deterministic:false,
    runs:[[1,5],[5,3]].map((scores,i) => ({
      checkpoint: 'checkpoint-'+i, sha256:'d'.repeat(64), training_steps:i*1000,
      episodes:scores.map((score,j) => ({seed:j+7, score, steps:45}))
    }))
  }
}

test('table recomputes population deviation, median and paired wins', () => {
  const [first, second] = compare(sample())
  assert.equal(first.deviation, 2)
  assert.equal(second.median, 4)
  assert.equal(second.avg-first.avg, 1)
  assert.equal(second.wins, 1)
})

test('mismatched seeds and invalid scores are rejected', () => {
  const report = sample()
  report.runs[1].episodes[1].seed++
  assert.throws(() => compare(report), /Incompatible/)
  report.runs[1].episodes[1].seed--
  report.runs[1].episodes[1].score = NaN
  assert.throws(() => compare(report), /Incompatible/)
})
