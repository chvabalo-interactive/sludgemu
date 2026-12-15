#include "hle/d3d12/queue_backlog.h"

#include <stdlib.h>
#include <string.h>

BacklogOp* backlog_push(QueueBacklog* b) {
    if (b->count == b->capacity) {
        u32 capacity = b->capacity ? b->capacity * 2 : 16;
        BacklogOp* grown = (BacklogOp*)malloc(capacity * sizeof(BacklogOp));
        if (!grown)
            return nullptr;
        // Unwrapped into the new storage: oldest first from 0.
        for (u32 i = 0; i < b->count; i++)
            grown[i] = b->ops[(b->first + i) % b->capacity];
        free(b->ops);
        b->ops = grown;
        b->first = 0;
        b->capacity = capacity;
    }
    BacklogOp* op = &b->ops[(b->first + b->count) % b->capacity];
    memset(op, 0, sizeof(*op));
    b->count++;
    return op;
}

void backlog_pop(QueueBacklog* b) {
    if (!b->count)
        return;
    b->first = (b->first + 1) % b->capacity;
    b->count--;
}

u32 backlog_coalesce_execute_count(const QueueBacklog* b, bool (*ready)(const BacklogOp& op, void* context),
                                   void* context) {
    const BacklogOp* first = backlog_peek(b, 0);
    if (!first || first->kind != BACKLOG_EXECUTE || !ready(*first, context))
        return 0;
    ID3D12CommandList* seen[BACKLOG_LISTS];
    u32 total_lists = 0;
    for (u32 j = 0; j < first->count && total_lists < BACKLOG_LISTS; j++)
        seen[total_lists++] = first->lists[j];
    u64 last_number = first->number;
    u32 run = 1;
    for (; run < b->count && run < BACKLOG_LISTS; run++) {
        const BacklogOp* op = backlog_peek(b, run);
        if (op->kind != BACKLOG_EXECUTE || !ready(*op, context))
            break;
        if (op->number < last_number)
            break;
        if (total_lists + op->count > BACKLOG_LISTS)
            break;
        bool dup = false;
        for (u32 j = 0; j < op->count && !dup; j++) {
            ID3D12CommandList* list = op->lists[j];
            for (u32 k = 0; k < total_lists; k++) {
                if (seen[k] == list) {
                    dup = true;
                    break;
                }
            }
        }
        if (dup)
            break;
        for (u32 j = 0; j < op->count; j++)
            seen[total_lists++] = op->lists[j];
        last_number = op->number;
    }
    return run;
}

BacklogOp* backlog_run_ready(QueueBacklog* b, bool (*ready)(const BacklogOp& op, void* context),
                             void (*run)(BacklogOp& op, void* context), void* context) {
    while (BacklogOp* op = backlog_front(b)) {
        if (!ready(*op, context))
            return op;
        run(*op, context);
        backlog_pop(b);
    }
    return nullptr;
}

BacklogOp* backlog_run_ready_batched(QueueBacklog* b, bool (*ready)(const BacklogOp& op, void* context),
                                     void (*run_execute_batch)(BacklogOp* const* ops, u32 op_count,
                                                               void* context),
                                     void (*run)(BacklogOp& op, void* context),
                                     void (*on_pop)(u32 count, void* context), void* context) {
    while (BacklogOp* op = backlog_front(b)) {
        if (!ready(*op, context))
            return op;
        if (op->kind == BACKLOG_EXECUTE && run_execute_batch) {
            u32 n = backlog_coalesce_execute_count(b, ready, context);
            if (!n)
                n = 1;
            if (n > BACKLOG_LISTS)
                n = BACKLOG_LISTS;
            BacklogOp* batch[BACKLOG_LISTS];
            for (u32 i = 0; i < n; i++)
                batch[i] = backlog_peek(b, i);
            run_execute_batch(batch, n, context);
            for (u32 i = 0; i < n; i++)
                backlog_pop(b);
            if (on_pop)
                on_pop(n, context);
        } else {
            run(*op, context);
            backlog_pop(b);
            if (on_pop)
                on_pop(1, context);
        }
    }
    return nullptr;
}

void backlog_free(QueueBacklog* b) {
    free(b->ops);
    b->ops = nullptr;
    b->first = b->count = b->capacity = 0;
}
