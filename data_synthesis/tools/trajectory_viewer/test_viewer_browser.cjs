// Run against a locally served bundle; fixtures are intercepted in this browser only.
const assert = require("node:assert/strict");
const { chromium } = require("playwright");

(async () => {
  const browser = await chromium.launch({ headless: true });
  try {
    const page = await browser.newPage({ viewport: { width: 1600, height: 1000 } });
    const errors = [];
    page.on("pageerror", error => errors.push(error.message));
    const url = process.argv[2] || "http://127.0.0.1:8768/";
    await page.goto(url + "#case=AUD0000000003_1015");
    await page.locator(".trajectory-row").first().waitFor();
    assert(await page.locator("#source-units li").count() > 0);
    await page.locator(".llm-details").first().locator("summary").first().click();
    await page.screenshot({ path: "/tmp/input-audit-desktop.png", fullPage: false });
    await page.setViewportSize({ width: 390, height: 844 });
    await page.screenshot({ path: "/tmp/input-audit-mobile.png", fullPage: false });
    assert(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth));

    const summary = { accepted: [], steps: 0, final_completion: false };
    const step = (number, sampling, overrides = {}) => ({
      step: number, source_chunk: "This", source_cumulative: "This", committed_before: "",
      source_input_provenance: "logged", translation_delta: "", translation_cumulative: "",
      action: "READ", selected_futures: [], raw_stats: [], consensus_summary: { ...summary },
      sampling, future_source_prefix: "unused prepared prefix", ...overrides,
    });
    const fixtures = [
      step(1, { status: "invoked", input_source_prefix: " This\n", context_mode: "source-only" }),
      step(2, { status: "skipped", reason: "source_sentence_end" }, {
        translation_delta: "text.", translation_cumulative: "text.", action: "WRITE",
        consensus_summary: { ...summary, sentence_completion: true },
        boundary_close: { raw_delta: "text,", delta: "text.", terminal: ".", reason: "replaced" },
      }),
      step(3, { status: "skipped", reason: "no_new_source" }),
      step(4, { status: "invoked", input_source_prefix: "Next" }, {
        consensus_summary: { ...summary, too_few_futures: true },
      }),
      step(5, { status: "unknown", reason: "not_recorded" }),
    ];
    await page.route("**/data/review.json", route => route.fulfill({ json: {
      meta: { run_name: "TEST FIXTURE - NOT EXPERIMENT RESULTS" },
      cases: [{ utt_id: "fixture", task: "test", row_index: 0, metrics: {}, steps: fixtures,
        src_text_full: ["This test."], source_full_text: "This test.", write_steps: 1, read_steps: 4 }],
    } }));
    await page.setViewportSize({ width: 1600, height: 1000 });
    const fixtureUrl = new URL(url);
    fixtureUrl.searchParams.set("qa", "fixture");
    fixtureUrl.hash = "case=fixture";
    await page.goto(fixtureUrl.href);
    await page.locator("#case-id").filter({ hasText: "fixture" }).waitFor();
    const rows = page.locator(".trajectory-row");
    assert.equal(await rows.count(), 5);
    assert.equal(await rows.nth(0).locator(".sampler-prefix").textContent(), " This\n");
    assert.match(await rows.nth(1).locator(".sampler-prefix").textContent(), /英文句子已结束/);
    assert.match(await rows.nth(1).locator(".translator-mode").textContent(), /直接补完/);
    assert.match(await rows.nth(2).locator(".translator-mode").textContent(), /不调用翻译器/);
    assert.match(await rows.nth(3).locator(".translator-mode").textContent(), /Futures 不足/);
    assert.match(await rows.nth(4).locator(".prefix-status").textContent(), /UNKNOWN/);
    const panels = page.locator(".llm-details");
    await panels.nth(0).locator("summary").first().click();
    await panels.nth(1).locator("summary").first().click();
    await page.waitForFunction(() => document.querySelectorAll(".llm-inputs .input-field").length > 10);
    assert.match(await panels.nth(0).innerText(), /不传入中文/);
    assert.match(await panels.nth(0).innerText(), /" This\\n"/);
    assert.match(await panels.nth(1).innerText(), /text,/);
    assert.match(await panels.nth(1).innerText(), /text\./);
    assert.equal(await panels.nth(1).locator(".translator-probe").count(), 1);
    assert.deepEqual(errors, []);
    console.log("Browser QA passed: desktop/mobile, exact prefixes, skip reasons, boundary audit, no JS errors.");
  } finally {
    await browser.close();
  }
})().catch(error => { console.error(error); process.exitCode = 1; });
