use super::{CliArgs, Trace};
use resadeq_core::{
    screen::Screen,
    ResadeqError::{InvalidInput, IoError},
    ResadeqResult,
};
use std::{
    io::Write,
    process::{Command, Stdio},
    time::Instant,
};

pub(super) fn run(args: &CliArgs) -> ResadeqResult<String> {
    let file = args
        .input
        .as_ref()
        .ok_or_else(|| InvalidInput("screen requires --input CSV".into()))?;
    let io = |e: std::io::Error| IoError(e.to_string());
    let trace = Trace::parse(&std::fs::read_to_string(file).map_err(io)?)?;
    let screen = Screen::new(
        &trace,
        args.firm
            .ok_or_else(|| InvalidInput("missing --firm-mw".into()))?,
        args.block,
        args.battery,
    )?;
    let years = args.years.unwrap_or(10000);
    let seed = u32::try_from(args.seed.unwrap_or(20261231))
        .map_err(|_| InvalidInput("screen seed must fit u32".into()))?;
    let repeats = args.repeats.unwrap_or(1);
    if !(1..=100).contains(&repeats) || years == 0 || years > u32::MAX as usize / 8760 {
        return Err(InvalidInput("invalid screen years or repeats".into()));
    }
    let threads = match args.threads.unwrap_or(0) {
        0 => std::thread::available_parallelism().map_err(io)?.get(),
        n => n,
    };
    let mut annual = vec![[0; 3]; years];
    let mut times = Vec::with_capacity(repeats);
    if args.metal {
        let bin = std::env::current_exe()
            .map_err(io)?
            .with_file_name("resadeq-metal");
        let mut child = Command::new(bin)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .map_err(io)?;
        let mut input = child
            .stdin
            .take()
            .ok_or_else(|| IoError("missing Metal pipe".into()))?;
        writeln!(
            input,
            "{years} {seed} {} {} {threads} {repeats}",
            args.block, args.battery
        )
        .map_err(io)?;
        writeln!(
            input,
            "{}",
            screen
                .residual_mw()
                .iter()
                .map(i32::to_string)
                .collect::<Vec<_>>()
                .join(" ")
        )
        .map_err(io)?;
        drop(input);
        let res = child.wait_with_output().map_err(io)?;
        if !res.status.success() {
            return Err(IoError("Metal execution failed".into()));
        }
        let output = String::from_utf8(res.stdout).map_err(|e| IoError(e.to_string()))?;
        let mut vals = output.split_whitespace();
        let bad = || IoError("invalid Metal output".into());
        for _ in 0..repeats {
            times.push(
                vals.next()
                    .and_then(|s| s.parse::<f64>().ok())
                    .ok_or_else(bad)?,
            );
        }
        for x in annual.iter_mut().flatten() {
            *x = vals.next().and_then(|s| s.parse().ok()).ok_or_else(bad)?;
        }
    } else {
        screen.run(seed, threads, &mut annual)?;
        for _ in 0..repeats {
            let t = Instant::now();
            screen.run(seed, threads, &mut annual)?;
            times.push(t.elapsed().as_secs_f64() * 1000.);
            std::hint::black_box(&annual);
        }
    }
    let mean = |k: usize| annual.iter().map(|row| f64::from(row[k])).sum::<f64>() / years as f64;
    let raw = if args.repeats.is_some() {
        format!(",\"annual\":{annual:?}")
    } else {
        String::new()
    };
    Ok(format!("{{\"mode\":\"screen\",\"years\":{years},\"metal\":{},\"lole_days_per_yr\":{},\"lolh_hours_per_yr\":{},\"eue_mwh_per_yr\":{},\"times_ms\":{times:?}{raw}}}",args.metal,mean(0),mean(1),mean(2)))
}
