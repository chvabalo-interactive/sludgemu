// Flat compute guest-CFG tail sharing. These are instructions, not just opcode tags: literals and
// relative branch offsets are decoded from real AMD words. Edges here are in build_blocks order.
#include <string.h>

#include "shader/translate_internal.h"
#include "shader/translate_ir.h"
#include "test.h"

static void tail_test_case(u32 arm_a, u32 arm_b, u32 literal_a, u32 literal_b,
                           bool split_exit, bool backedge, bool expect_shared) {
    // All arms have 2 input words, with s_nop padding for single-word instructions. The two
    // branch displacements intentionally differ but lead to the same block unless split_exit.
    const u32 words[] = {0xbf840004,
                         arm_a, literal_a, 0xbf820003,
                         arm_b, literal_b, 0xbf820000,
                         0xbf810000, 0xbf810000};
    RdnaInst insts[9] = {};
    Block blocks[5] = {};
    const u32 ends[] = {1,4,7,8,9};
    u32 count = 0, pos = 0;
    for (u32 b = 0; b < 5; ++b) {
        blocks[b].first = count;
        while (pos < ends[b]) {
            if (!rdna_decode(words, 9, pos * 4, &insts[count])) {
                CHECK(false);
                return;
            }
            pos += insts[count++].dwords;
        }
        CHECK(pos == ends[b]);
        blocks[b].end = count;
        blocks[b].next[0] = blocks[b].next[1] = -1;
    }
    blocks[0].next[0] = 2;
    blocks[0].next[1] = 1;
    blocks[1].next[0] = backedge ? 0 : 3;
    blocks[2].next[0] = backedge ? 0 : (split_exit ? 4 : 3);
    TagState entries[5] = {};
    Translator t = {};
    t.block_entry = entries;
    t.program.insts = insts;
    t.program.count = count;
    t.program.blocks = blocks;
    t.program.block_count = 5;
    t.code = (const u8*)words;
    bool changed = flow_share_flat_tails(t);
    CHECK(changed == expect_shared);
    CHECK((blocks[0].next[0] == blocks[0].next[1]) == expect_shared);
    if (backedge)
        CHECK(blocks[1].next[0] == 0 && blocks[2].next[0] == 0);
}

// A load through s[4:5] can be a code-pool load or an ordinary GPU VA load. Joining these sites
// used to produce structurally valid DXIL that requested a GPU page instead of returning the
// branch encoding in the code pool. Use enough branch leaders to exercise the production threshold.
static void test_tail_pc_address_space() {
    constexpr u32 leaders = 1100;
    constexpr u32 duplicated_loads = 32;
    u32 p[leaders + 6 + 4 * duplicated_loads + 1 + 18];
    for (u32 j = 0; j < leaders; ++j)
        p[j] = 0xbf820000;
    // A profitable merge before the PC witness forces the complete guarded proof path,
    // even though the two incompatible address-space tails must stay separate.
    u32 at = leaders;
    p[at++] = 0xbe8c0302; // table s2 -> s12
    p[at++] = 0xbe8d0380;
    p[at++] = 0xf4080406; // descriptor -> s[16:19]
    p[at++] = 0xfa000000;
    p[at++] = 0xbf068006; // compare s6
    p[at++] = 0xbf850000 | (2 * duplicated_loads + 1);
    for (u32 j = 0; j < duplicated_loads; ++j) {
        p[at++] = 0xe0002000;
        p[at++] = 0x80040808; // formatted load v8, index v8
    }
    p[at++] = 0xbf820000 | (2 * duplicated_loads);
    for (u32 j = 0; j < duplicated_loads; ++j) {
        p[at++] = 0xe0002000;
        p[at++] = 0x80040808;
    }
    const u32 tail[] = {
        0xbf068006, 0xbf850003, // choose PC path or dynamic-address path
        0xbe840306, 0xbe850307, 0xbf820002, // dynamic s[4:5] <- s[6:7]; jump to load B
        0xbe841f00, 0xbf820003, // s_getpc_b64; A's load must read the second word here
        0xf4000202, 0xfa000000, 0xbf820003, // load B
        0xf4000202, 0xfa000000, 0xbf820000, // load A
        0x7e080208, 0xe0701000, 0x80000402, 0xbf810000, // store result
    };
    memcpy(p + at, tail, sizeof(tail));
    at += (u32)(sizeof(tail) / sizeof(tail[0]));
    ShaderInfo info = {};
    info.stage = SHADER_COMPUTE;
    info.wave_size = info.threads[0] = 32;
    info.threads[1] = info.threads[2] = 1;
    info.thread_id_count = info.cs_flat = 1;
    info.user_sgprs = 8;
    info.resource_heap_sgpr = info.sampler_heap_sgpr = NO_HEAP_SGPR;
    info.parameter_count = 3;
    info.parameters[0].kind = USER_DATA_ROOT_UAV;
    info.parameters[0].dwords = 2;
    info.parameters[1].kind = USER_DATA_RESOURCE_TABLE;
    info.parameters[1].sgpr = 2;
    info.parameters[1].dwords = 1;
    info.parameters[1].range_count = 1;
    info.parameters[1].ranges[0] = {RANGE_SRV, 0, ~0u};
    info.parameters[2].kind = USER_DATA_CONSTANTS;
    info.parameters[2].sgpr = 3;
    info.parameters[2].dwords = 5;
    IrModule* ir = ir_create();
    IrShaderDesc desc = {};
    TranslatedShader out = {};
    bool ok = ir && shader_translate_ir(p, at * sizeof(u32), info, {32, 32}, ir, &desc, &out);
    CHECK(ok);
    if (ok) {
        Text dump = {};
        ir_dump(ir, &dump);
        CHECK(dump.data && strstr(dump.data, "0xBF820003"));
        dump.release();
    }
    out.hlsl.release();
    ir_destroy(ir);
}

static void test_tail_representation_guards() {
    TagState a = {}, b = {};
    a.exec_version = 1;
    b.exec_version = 2;
    CHECK(same_flat_tail_state(a, b)); // neither version has a surviving observer
    a.vgpr_const[4] = b.vgpr_const[4] = true;
    a.vgpr_exec[4] = b.vgpr_exec[4] = 1;
    CHECK(!same_flat_tail_state(a, b)); // same literal is valid in different lane sets
    a.vgpr_const[4] = b.vgpr_const[4] = false;
    a.sgpr[4] = make_tag(TAG_PC, 0);
    CHECK(!same_flat_tail_state(a, b));
    b.sgpr[4] = a.sgpr[4];
    a.source_conflict_sgpr[0] = 1;
    CHECK(!same_flat_tail_state(a, b));
    b.source_conflict_sgpr[0] = 1;
    a.spill_desc[0][31] = 9;
    CHECK(!same_flat_tail_state(a, b));
}

void test_shader_flow_tails() {
    rdna_init();
    test_tail_representation_guards();
    test_tail_pc_address_space();
    const u32 movlit = 0xbe8203ff, nop = 0xbf800000;
    tail_test_case(movlit, movlit, 0x7f800123, 0x7f800123, false, false, true);
    tail_test_case(movlit, movlit, 0x7f800123, 0x7f800124, false, false, false);
    tail_test_case(movlit, movlit, 17, 17, true, false, false);  // distinct successors
    tail_test_case(movlit, movlit, 17, 17, false, true, false);  // identical latch bodies
    tail_test_case(0xbe820380, 0xbe830380, nop, nop, false, false, false); // different dest
    tail_test_case(0xbe821f80, 0xbe821f80, nop, nop, false, false, false); // s_getpc_b64
    tail_test_case(0xbf8a0000, 0xbf8a0000, nop, nop, false, false, false); // s_barrier
    tail_test_case(0xe0701000, 0xe0701000, 0x80000102, 0x80000102, false, false, false); // store
}
