// One document's fast fields written in place into a caller's block (#55): the counterpart of FastRowReader for
// TieredQFastBlocks::write_row. A block laid out for `capacity` documents fixes every field's position (the placement:
// metadata arrays of padded entries, the code offset, and a nibble-lookup block's short tail), so a slot is written with
// the same position helpers the cache builders use, and the stored bytes equal what pack() writes for that document.
#pragma once
#include "tieredq/tieredq.h"
#include "tieredq_io.h"
#include "tieredq_layout.h"
#include "tieredq_scan_int8.h"
#include "tieredq_scan_lookup_x86.h"
#include <bit>
#include <cstring>
#include <memory>

namespace tq::tieredq_detail {
// Field positions of a block laid out for one capacity (TieredQFastBlocks' block shape).
struct BlockPlacement {
  size_t padded = 0, code_offset = 0, tail_block = SIZE_MAX, tail_docs = 0;
};

// Each slot stores one byte per nibble pair at base + pair * stride.
struct SlotChunks {
  size_t base = 0, stride = 0, chunk = 0, chunks = 0;
};

class FastTileWriter {
 public:
  // geometry_storage: the format's empty fast storage.
  FastTileWriter(std::shared_ptr<const FastScanCache> geometry_storage,size_t code_bytes,size_t centroids)
      : storage_(std::move(geometry_storage)),geometry_(*storage_),code_bytes_(code_bytes),centroids_(centroids) {}
  FastTileWriter(const FastTileWriter&)=delete;
  FastTileWriter& operator=(const FastTileWriter&)=delete;

  // Slot rows: a document's fast fields in slot order (factor u16 | correction u16 | centroid u8 | code chunks), so
  // placing a stored document in a block is a copy instead of write()'s per-group re-encoding.
  static constexpr size_t slot_header_bytes=2*sizeof(uint16_t)+sizeof(uint8_t);
  size_t slot_row_bytes() const { const auto c=chunks_of({},0); return slot_header_bytes+c.chunks*c.chunk; }
  // row: one encode() row; probe: zeroed block_bytes of a one-document block of `placement` (written and re-zeroed).
  void encode_slot(const uint8_t* row,const BlockPlacement& placement,uint8_t* probe,uint8_t* out) const {
    write(probe,placement,0,row);
    std::memcpy(out,probe,sizeof(uint16_t));
    std::memcpy(out+sizeof(uint16_t),probe+placement.padded*sizeof(uint16_t),sizeof(uint16_t));
    out[2*sizeof(uint16_t)]=probe[placement.padded*2*sizeof(uint16_t)];
    const auto c=chunks_of(placement,0);
    uint8_t* codes=probe+placement.code_offset;
    for (size_t i=0;i<c.chunks;++i) {
      std::memcpy(out+slot_header_bytes+i*c.chunk,codes+c.base+i*c.stride,c.chunk);
      std::memset(codes+c.base+i*c.stride,0,c.chunk);
    }
    std::memset(probe,0,placement.padded*(2*sizeof(uint16_t)+sizeof(uint8_t)));
  }
  // Same bytes as write() of the row slot_row was encoded from.
  void write_slot(uint8_t* block,const BlockPlacement& placement,size_t slot,const uint8_t* slot_row) const {
    std::memcpy(block+slot*sizeof(uint16_t),slot_row,sizeof(uint16_t));
    std::memcpy(block+(placement.padded+slot)*sizeof(uint16_t),slot_row+sizeof(uint16_t),sizeof(uint16_t));
    block[placement.padded*2*sizeof(uint16_t)+slot]=slot_row[2*sizeof(uint16_t)];
    const auto c=chunks_of(placement,slot);
    uint8_t* codes=block+placement.code_offset+c.base;
    const uint8_t* source=slot_row+slot_header_bytes;
    for (size_t i=0;i<c.chunks;++i) codes[i*c.stride]=source[i];
  }
  SlotChunks chunks_of(const BlockPlacement& placement,size_t slot) const {
    const size_t pairs=geometry_.lookup->pairs(),block=slot/lookup_block_docs;
    return {block*pairs*lookup_block_docs+slot%lookup_block_docs,
            block==placement.tail_block ? placement.tail_docs : lookup_block_docs,1,pairs};
  }

  void write(uint8_t* block,const BlockPlacement& placement,size_t slot,const uint8_t* row) const {
    if (row[code_bytes_]>=centroids_) bad("invalid fast centroid id");
    const Layout layout{code_bytes_};
    store_half(block,slot,layout.half(row,layout.factor_offset()));
    store_half(block+placement.padded*sizeof(uint16_t),slot,layout.half(row,layout.correction_offset()));
    block[placement.padded*2*sizeof(uint16_t)+slot]=row[code_bytes_];
    uint8_t* codes=block+placement.code_offset;
    write_lookup(codes,placement,slot,row);
  }

 private:
  // Host-order binary16 bits, as pack() copies the cache's arrays and scans borrow them.
  static void store_half(uint8_t* values,size_t slot,uint16_t bits) { std::memcpy(values+slot*sizeof(uint16_t),&bits,sizeof(bits)); }

  // Pair rows lie lookup_block_docs apart, or tail_docs apart in the short tail block; each pair byte holds two groups'
  // nibbles, so the slot's other nibble belongs to a neighbouring group.
  void write_lookup(uint8_t* codes,const BlockPlacement& placement,size_t slot,const uint8_t* row) const {
    const auto& lookup=*geometry_.lookup;
    const size_t block=slot/lookup_block_docs,stride=block==placement.tail_block ? placement.tail_docs : lookup_block_docs;
    uint8_t* first=codes+block*lookup.pairs()*lookup_block_docs+slot%lookup_block_docs;
    for (size_t g=0;g<lookup.groups.size();++g) {
      const uint8_t code=uint8_t(lookup_group_code(lookup,lookup.groups[g],row));
      const size_t shift=g%lookup_pair_groups*lookup_code_bits;
      uint8_t& pair=first[g/lookup_pair_groups*stride];
      pair=uint8_t((pair&~((lookup_table_entries-1)<<shift))|(code<<shift));
    }
  }

  std::shared_ptr<const FastScanCache> storage_;
  const FastScanCache& geometry_;
  size_t code_bytes_,centroids_;
};
} // namespace tq::tieredq_detail
