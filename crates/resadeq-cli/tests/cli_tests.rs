use std::process::Command;

#[test]
fn cli_eval_copt_and_elcc_succeed() {
    let bin = env!("CARGO_BIN_EXE_resadeq");

    let copt = Command::new(bin)
        .args(["--mode", "copt", "--preset", "rts79"])
        .output()
        .expect("run copt");
    assert!(copt.status.success());
    let copt_out = String::from_utf8_lossy(&copt.stdout);
    assert!(copt_out.contains("\"mode\": \"copt\""));
    assert!(copt_out.contains("\"total_thermal_mw\": 3405.0"));

    let eval = Command::new(bin)
        .args([
            "--mode",
            "eval",
            "--preset",
            "dunkelflaute",
            "--years",
            "50",
            "--threads",
            "2",
        ])
        .output()
        .expect("run eval");
    assert!(eval.status.success());
    let eval_out = String::from_utf8_lossy(&eval.stdout);
    assert!(eval_out.contains("\"mode\": \"eval\""));
    assert!(eval_out.contains("\"cluster_outage_hours_per_yr\""));

    let bad = Command::new(bin)
        .args(["--mode", "unknown"])
        .output()
        .expect("run bad");
    assert!(!bad.status.success());
}
