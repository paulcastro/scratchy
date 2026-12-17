// SPDX-License-Identifier: Apache-2.0
//! A rounded-up BiasAdd grid must write the four live outputs and leave the tail alone.

mod common;

use common::Dtype;
use objc2_metal::MTLSize;
use scratchy_target_metal::aot::baked_pipeline;
use scratchy_target_metal::device::detect_device;
use scratchy_target_metal::tape::constants::ConstantValue;

fn run(dtype: Dtype) {
    let Some(dev) = detect_device() else {
        eprintln!("skipping: no Metal 4 GPU");
        return;
    };
    let device = dev.device;
    const GROUP: usize = 256;
    const SENTINEL: u16 = 0x7fff;
    let symbol = format!("bias_add_bounded_{}", dtype.tag());

    // Keep surplus-lane reads in-bounds even with the guard removed.
    let mut input = [0.0; GROUP];
    input[..4].copy_from_slice(&[1.0, 2.0, 3.0, 4.0]);
    let input = common::shared_bytes(&device, &dtype.bytes(&input));
    let bias = common::shared_bytes(&device, &dtype.bytes(&[8.0, 16.0]));
    let mut out = [SENTINEL; GROUP];
    out[..4].fill(0);
    let out = common::shared_slice(&device, &out);
    let pipeline = baked_pipeline(
        &device,
        "elementwise",
        &symbol,
        vec![ConstantValue::uint(0, 2), ConstantValue::uint(9, 4)],
    )
    .expect("bounded BiasAdd pipeline");
    if !common::dispatch_threadgroups(
        &device,
        &pipeline,
        &[&input, &bias, &out],
        MTLSize {
            width: 1,
            height: 1,
            depth: 1,
        },
        MTLSize {
            width: GROUP,
            height: 1,
            depth: 1,
        },
    ) {
        return;
    }

    let got = common::read_slice::<u16>(&out, GROUP);
    let want = dtype.bytes(&[9.0, 18.0, 11.0, 20.0]);
    for (element, bits) in got[..4].iter().enumerate() {
        assert_eq!(
            bits.to_le_bytes(),
            want[element * 2..element * 2 + 2],
            "{symbol}: output element {element}"
        );
    }
    for (i, &bits) in got[4..].iter().enumerate() {
        assert_eq!(bits, SENTINEL, "{symbol}: sentinel tail element {i}");
    }
}

#[test]
fn bias_add_f16_leaves_surplus_lanes_untouched() {
    run(Dtype::F16);
}

#[test]
fn bias_add_bf16_leaves_surplus_lanes_untouched() {
    run(Dtype::Bf16);
}
