// Fast-payload parsing shared by flat and IVF index loaders: validates the kind and level configuration against
// the model, then reads straight into the final cache layout.
#pragma once
#include "tieredq/tieredq.h"
#include "tieredq_fast_storage.h"
#include "tieredq_fast_fine.h"

namespace tq {
template<class Reader> void TieredQIndex::read_fast_payload(Reader& reader,size_t rows,bool allow_implicit_centroid) {
  using namespace tieredq_detail;
  if (!fast_mode_ || count_) bad("fast payload needs an empty fast index");
  const uint32_t version=reader.u32();
  const bool narrow_payload=version==fast_narrow_split_version;
  bool compact_meta=version==fast_compact_meta_version;
  bool implicit_centroid=false;
  bool payload_has_fine=false;
  const bool custom=version==fast_external_split_version;
  if (custom) {
    const uint32_t flags=reader.u32();
    if (!(flags&fast_flag_fine_tiers) || (flags&~(fast_flag_fine_tiers|fast_flag_external_fine|fast_flag_compact_meta)))
      bad("invalid custom split flags");
    const auto n=reader.u32();
    if (!n || n>codec_.coded_dimensions()) bad("invalid split piece count");
    std::vector<std::pair<uint32_t,uint8_t>> pieces(n);
    for (auto& [dims,width]:pieces) {
      dims=reader.u32();
      reader.bytes(&width,1);
    }
    configure_split_pieces(pieces);
    target_prefix_bits_=prefix_code_bits();
    external_fine_=flags&fast_flag_external_fine;
    compact_meta=flags&fast_flag_compact_meta;
  } else if (narrow_payload) {
    const uint32_t flags=reader.u32();
    if (flags&~(fast_flag_implicit_centroid|fast_flag_fine_tiers|fast_flag_compact_meta)) bad("invalid fast payload flags");
    payload_has_fine=(flags&fast_flag_fine_tiers)!=0;
    compact_meta=(flags&fast_flag_compact_meta)!=0;
    implicit_centroid=(flags&fast_flag_implicit_centroid)!=0;
    if (!payload_has_fine || !fine_tiers_ || !fine_tiers_->narrow_split) bad("fast payload narrow-split mismatch");
    if (implicit_centroid) bad("unexpected implicit-centroid fast payload");
  } else if (compact_meta) {
    const uint32_t flags=reader.u32();
    if (flags&~(fast_flag_implicit_centroid|fast_flag_fine_tiers)) bad("invalid fast payload flags");
    payload_has_fine=(flags&fast_flag_fine_tiers)!=0;
    implicit_centroid=(flags&fast_flag_implicit_centroid)!=0;
  } else {
    payload_has_fine=version==fine_payload_version;
    implicit_centroid=!payload_has_fine && allow_implicit_centroid && version==fast_implicit_centroid_version;
    if (!implicit_centroid && !payload_has_fine && version!=fast_payload_version)
      bad("unsupported fast payload version");
  }
  if (!custom && !narrow_payload) {
    if (!payload_has_fine) {
      if (fine_tiers_ && fine_tiers_->narrow_split) fine_tiers_.reset();
      if (fine_tiers_) bad("fast payload fine-tier mismatch");
      if (implicit_centroid && !allow_implicit_centroid) bad("unexpected implicit-centroid fast payload");
    } else {
      // Legacy uniform fine-tier payload (v3 or v5 with fine flag): switch from auto narrow-split to uniform prefix.
      if (!codec_.fast_prefix_bits()) bad("fast payload fine-tier mismatch");
      if (!fine_tiers_ || fine_tiers_->narrow_split) {
        size_t fine_bytes=0;
        auto tiers=FastFine::layout(codec_.tiers_,codec_.fast_prefix_bits(),fine_bytes);
        auto prefix=codec_.prefix_view(FastFine::prefix_tiers(tiers));
        auto fine=std::make_shared<FastFine>(FastFine{std::move(prefix),std::move(tiers),fine_bytes,nullptr,{},false});
        fine_tiers_=fine;
        const auto geometry=make_fast_storage(nullptr,0);
        const TieredQ& view=fine->prefix;
        fine->reader=std::make_shared<const FastRowReader>(*geometry,view.levels_,view.tiers_,
            view.coded_dimensions(),view.code_bytes(),view.bytes_per_vector());
      }
      if (implicit_centroid) bad("unexpected implicit-centroid fast payload");
    }
  }
  const TieredQ& codec=scan_codec();
  const uint32_t kind=reader.u32(),level_max=reader.u32();
  const bool byte_codes=kind==fast_byte_code_kind;
  const bool code_lookup=byte_codes || kind==fast_packed_code_kind;
  if (kind!=fast_lookup_kind && kind!=fast_levels_kind && !code_lookup) bad("invalid fast payload kind");
  const bool lookup=kind==fast_lookup_kind;
  if ((lookup && (level_max || !fast_lookup_supported(codec.tiers_))) ||
      (code_lookup && level_max!=fast_code_lookup_levels) ||
      (!lookup && !code_lookup && level_max!=x86_fast_level_max && level_max!=arm_fast_level_max)) bad("invalid fast level configuration");
  auto storage=make_fast_storage(nullptr,0,lookup,int(level_max),compact_meta);
  read_fast_storage(reader,*storage,rows,codec.config().num_centroids,byte_codes,implicit_centroid,compact_meta);
  if (fine_tiers_ && !external_fine_) {
    // Room for the read slack up front, so appending it does not reallocate (a transient copy of every fine row).
    fine_.reserve(product(rows,fine_tiers_->fine_bytes)+fine_read_slack);
    read_fast_bytes(reader,fine_,product(rows,fine_tiers_->fine_bytes));
    fine_tiers_->validate_fine_rows(fine_.data(),rows);
    fine_.resize(fine_.size()+fine_read_slack);
  }
  if (reader.remaining()) bad("trailing fast payload bytes");
  fast_=std::move(storage);count_=rows;
}
} // namespace tq
