//! `vi0os profile <file.gguf>`: where the time of one request goes. A chat request
//! runs as the worker runs it (prefill in steps of up to MAX_ROWS rows, then one
//! token a step), first without measuring anything inside it (the wall clock), then
//! again with an event after every op (the GPU's own time per op). What the wall
//! clock spends beyond the GPU's time is launches, waits and the CPU. The same is
//! done for 8 requests at once, as in the load test.
use super::*;

/// The prompts of the load test (src/bin/loadtest.rs) and one long one.
const SHORT: &str = "Explain in two sentences what a page cache is.";

struct Run {
    prefill_ms: f64,
    prefill_steps: usize,
    decode_ms: f64,
    decode_steps: usize,
    tokens: usize,
}

/// Runs `n` copies of the request to the end, timing prefill (until every one has
/// its first token) and decoding apart. With `prof`, the GPU time per op of each
/// phase is collected too.
fn request(m: &Model, prompt: &[u32], n: usize, max_tokens: usize, prof: bool) -> R<(Run, Option<Prof>, Option<Prof>)> {
    let params = Params { max_tokens, temperature: 0.0, top_p: 1.0, seed: 1 };
    let mut pages = m.pages();
    let mut seqs = Vec::new();
    for _ in 0..n {
        seqs.push(m.seq(prompt.to_vec(), params, &mut pages)?.ok_or("the KV pool is too small")?);
    }
    let mut run = Run { prefill_ms: 0.0, prefill_steps: 0, decode_ms: 0.0, decode_steps: 0, tokens: 0 };
    let (mut first, mut done) = (vec![false; n], vec![false; n]);
    let (mut pre, mut dec) = (None, None);
    m.profile(prof);
    let mut prefilling = true;
    while done.iter().any(|d| !d) {
        let live: Vec<usize> = (0..n).filter(|&i| !done[i]).collect();
        let mut batch: Vec<Seq> = Vec::new();
        for &i in live.iter().rev() {
            batch.push(seqs.swap_remove(i));
        }
        batch.reverse();
        let t = std::time::Instant::now();
        let events = m.step_seqs(&mut batch)?;
        let ms = t.elapsed().as_secs_f64() * 1e3;
        for (k, s) in live.iter().zip(batch) {
            seqs.insert(*k, s);
        }
        for (j, out) in events {
            let i = live[j];
            match out {
                Out::Text(_) => {
                    first[i] = true;
                    run.tokens += 1;
                }
                Out::Done(_) => done[i] = true,
            }
        }
        if prefilling {
            run.prefill_ms += ms;
            run.prefill_steps += 1;
            if first.iter().all(|&f| f) {
                prefilling = false;
                pre = m.profile(prof);
            }
        } else {
            run.decode_ms += ms;
            run.decode_steps += 1;
        }
    }
    if prof {
        dec = m.profile(false);
    }
    Ok((run, pre, dec))
}

fn table(label: &str, wall_ms: f64, steps: usize, p: &Prof) {
    let gpu: f64 = p.totals.iter().filter(|e| !e.0.starts_with("cpu")).map(|e| e.1).sum::<f64>() / steps.max(1) as f64;
    let wall = wall_ms / steps.max(1) as f64;
    println!("  {label}: {wall:.2} ms a step (wall clock), the GPU busy {gpu:.2} ms of it, the rest {:.2} ms", wall - gpu);
    let mut rows: Vec<&(String, f64)> = p.totals.iter().collect();
    rows.sort_by(|a, b| b.1.total_cmp(&a.1));
    for (name, ms) in rows {
        let per = ms / steps.max(1) as f64;
        println!("    {name:<34} {per:>8.3} ms  {:>5.1}%", 100.0 * per / wall);
    }
}

pub fn run(path: &Path) -> R<()> {
    let m = Model::load(path, 4096, Gpu::open(0)?)?;
    let short = m.encode(&m.chat_prompt(&[("user".into(), SHORT.into())]));
    let long_text = std::iter::repeat("The operating system keeps recently used file pages in memory. ").take(40).collect::<String>();
    let long = m.encode(&m.chat_prompt(&[("user".into(), format!("{long_text}\nSummarise this."))]));
    println!("{} ({:?})", path.display(), m.hp.arch);
    for (label, prompt, n) in [("1 request, short prompt", &short, 1), ("1 request, long prompt", &long, 1), ("8 requests at once, short prompt", &short, 8)] {
        // Once to warm up, once on the wall clock, once with events.
        request(&m, prompt, n, 48, false)?;
        let (wall, _, _) = request(&m, prompt, n, 48, false)?;
        let (_, pre, dec) = request(&m, prompt, n, 48, true)?;
        println!(
            "\n{label}: {} prompt tokens; prefill {:.1} ms ({} steps); {} tokens decoded in {:.1} ms, {:.1} ms a step, {:.0} tok/s",
            prompt.len(),
            wall.prefill_ms,
            wall.prefill_steps,
            wall.tokens,
            wall.decode_ms,
            wall.decode_ms / wall.decode_steps.max(1) as f64,
            (wall.tokens.saturating_sub(n)) as f64 / (wall.decode_ms / 1e3)
        );
        if let Some(p) = pre {
            table("prefill", wall.prefill_ms, wall.prefill_steps, &p);
        }
        if let Some(p) = dec {
            table("decode", wall.decode_ms, wall.decode_steps, &p);
        }
    }
    Ok(())
}
