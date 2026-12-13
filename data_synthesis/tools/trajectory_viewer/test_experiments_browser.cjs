// Test fixtures are intercepted in this browser only, never published as results.
const assert = require("node:assert/strict");
const { chromium } = require("playwright");

(async () => {
  const browser = await chromium.launch({ headless: true });
  try {
    const page = await browser.newPage({ viewport: { width: 1600, height: 1050 } });
    const errors = [];
    page.on("pageerror", error => errors.push(error.message));
    const base = process.argv[2] || "http://127.0.0.1:8768/";
    const url = base + "experiments.html#case=AUD0000000003_1015";
    await page.goto(url);
    await page.locator("#chunks tr").first().waitFor();
    assert.equal(await page.locator("#chunks tr").count(), 15);
    assert.equal(await page.locator("#score-rows tr").count(), 50);
    assert.match(await page.locator("#case-difference").innerText(), /未完成/);
    assert.match(await page.locator("#outcomes .panel").first().innerText(), /66.02/);
    assert.match(await page.locator("#outcomes .panel").last().innerText(), /等待结果/);
    assert.equal(await page.locator("#chunks tr").nth(1).locator(".sampler-prefix").first().textContent(), "And the fork flew into a");
    await page.screenshot({ path: "/tmp/experiments-desktop.png", fullPage: false });
    await page.setViewportSize({ width: 390, height: 844 });
    assert(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth));
    await page.screenshot({ path: "/tmp/experiments-mobile.png", fullPage: false });

    await page.setViewportSize({ width: 1600, height: 1050 });
    await page.selectOption("#right-experiment", "baseline");
    await page.waitForFunction(() => document.getElementById("case-difference").textContent.includes("右减左"));
    assert.match(await page.locator("#aggregate").innerText(), /50\/50/);
    assert.match(await page.locator("#case-difference").innerText(), /-41.87/);
    await page.selectOption("#case-select", "AUD0000000003_1125");
    assert.match(page.url(), /AUD0000000003_1125/);
    await page.click("#trajectory-link");
    await page.locator("#case-id").filter({ hasText: "AUD0000000003_1125" }).waitFor();
    await page.click("#experiments-tab");
    await page.locator("#case-id").filter({ hasText: "AUD0000000003_1125" }).waitFor();

    const registry = await (await page.request.get(base + "experiments.json")).json();
    const old = await (await page.request.get(base + "source_only_boundary/data/review.json")).json();
    const incoming = structuredClone(old);
    incoming.meta.run_name = "BROWSER TEST FIXTURE ONLY";
    const example = incoming.cases.find(c => c.utt_id === "AUD0000000003_1015");
    example.metrics.bleu_char -= 10;
    example.metrics.laal_text += 3;
    example.steps[1].sampling.input_source_prefix = " <img src=x onerror=alert(1)>\n";
    registry.experiments.find(e => e.id === "suffix_icl_v3").status = "complete";
    registry.experiments.find(e => e.id === "suffix_icl_v3").label = "BROWSER TEST FIXTURE ONLY";
    await page.route("**/experiments.json", route => route.fulfill({ json: registry }));
    await page.route("**/suffix_icl_v3/data/review.json", route => route.fulfill({ json: incoming }));
    await page.goto(url);
    await page.waitForFunction(() => document.getElementById("case-difference").textContent.includes("-10.00"));
    assert.match(await page.locator("#case-difference").innerText(), /\+3.00/);
    assert.equal(await page.locator("#score-rows tr").first().locator(".negative").count(), 2);
    assert.equal(await page.locator("#chunks img").count(), 0);
    assert.equal(await page.locator("#chunks tr").nth(1).locator(".sampler-prefix").last().textContent(), " <img src=x onerror=alert(1)>\n");
    example.steps[0].source_chunk = "mismatched input";
    await page.click("#refresh");
    await page.locator("#load-error").waitFor();
    assert.match(await page.locator("#load-error").innerText(), /禁止作为同输入/);
    assert.equal(await page.locator("#score-rows tr").count(), 0);
    assert(await page.locator("#case-content").isHidden());
    assert.deepEqual(errors, []);
    console.log("Experiments browser QA passed: 50 IDs, pending != zero, negatives visible, same-case navigation, literal prefixes, mismatch rejection, desktop/mobile.");
  } finally { await browser.close(); }
})().catch(error => { console.error(error); process.exitCode = 1; });
