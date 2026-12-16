/* SPDX-FileCopyrightText: 2009-2010 NVIDIA Corporation
 * SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0
 *
 * Adapted code from NVIDIA Corporation. */

#include <algorithm>

#include "bvh/bvh2.h"

#include "scene/hair.h"
#include "scene/mesh.h"
#include "scene/object.h"
#include "scene/pointcloud.h"

#include "bvh/build.h"
#include "bvh/node.h"
#include "bvh/unaligned.h"

#include "util/progress.h"
#include "util/tbb.h"

CCL_NAMESPACE_BEGIN

BVHStackEntry::BVHStackEntry(const BVHNode *n, const int i) : node(n), idx(i) {}

int BVHStackEntry::encodeIdx() const
{
  return (node->is_leaf()) ? ~idx : idx;
}

BVH2::BVH2(const BVHParams &params_,
           const vector<Geometry *> &geometry_,
           const vector<Object *> &objects_)
    : BVH(params_, geometry_, objects_)
{
}

static void parallel_destroy_bvh(unique_ptr<BVHNode> &node, const int depth)
{
  if (!node || node->is_leaf() || depth >= 4) {
    node.reset();
    return;
  }
  InnerNode *inner = static_cast<InnerNode *>(node.get());
  const int n = inner->num_children();
  unique_ptr<BVHNode> children[InnerNode::kNumMaxChildren];
  for (int i = 0; i < n; ++i) {
    children[i] = std::move(inner->children[i]);
  }
  node.reset();
  tbb::task_group tg;
  for (int i = 1; i < n; ++i) {
    tg.run([&, i] { parallel_destroy_bvh(children[i], depth + 1); });
  }
  if (n > 0) {
    parallel_destroy_bvh(children[0], depth + 1);
  }
  tg.wait();
}

void BVH2::build(Progress &progress, Stats * /*unused*/)
{
  progress.set_substatus("Building BVH");

  /* build nodes */
  BVHBuild bvh_build(objects,
                     pack.prim_type,
                     pack.prim_index,
                     pack.prim_object,
                     pack.prim_time,
                     params,
                     progress);
  unique_ptr<BVHNode> bvh2_root = bvh_build.run();

  if (progress.get_cancel()) {
    parallel_destroy_bvh(bvh2_root, 0);
    return;
  }

  /* BVH builder returns tree in a binary mode (with two children per inner
   * node. Need to adopt that for a wider BVH implementations. */
  unique_ptr<BVHNode> root = widen_children_nodes(std::move(bvh2_root));

  if (progress.get_cancel()) {
    parallel_destroy_bvh(root, 0);
    return;
  }

  /* pack triangles */
  progress.set_substatus("Packing BVH triangles and strands");
  pack_primitives();

  if (progress.get_cancel()) {
    parallel_destroy_bvh(root, 0);
    return;
  }

  /* pack nodes */
  progress.set_substatus("Packing BVH nodes");
  pack_nodes(root.get());
  parallel_destroy_bvh(root, 0);
}

void BVH2::refit(Progress &progress)
{
  progress.set_substatus("Packing BVH primitives");
  pack_primitives();

  if (progress.get_cancel()) {
    return;
  }

  progress.set_substatus("Refitting BVH nodes");
  refit_nodes();
}

unique_ptr<BVHNode> BVH2::widen_children_nodes(unique_ptr<BVHNode> &&root)
{
  return std::move(root);
}

static void write_leaf_node(int4 *dst,
                            const LeafNode *leaf,
                            const int *prim_index,
                            const int *prim_type)
{
  int4 data[BVH_NODE_LEAF_SIZE];
  std::fill_n(data, BVH_NODE_LEAF_SIZE, zero_int4());
  if (leaf->num_triangles() == 1 && prim_index[leaf->lo] == -1) {
    /* object */
    data[0].x = ~(leaf->lo);
    data[0].y = 0;
  }
  else {
    /* triangle */
    data[0].x = leaf->lo;
    data[0].y = leaf->hi;
  }
  data[0].z = leaf->visibility;
  if (leaf->num_triangles() != 0) {
    data[0].w = prim_type[leaf->lo];
  }

  std::copy_n(data, BVH_NODE_LEAF_SIZE, dst);
}

static void write_aligned_node(int4 *dst,
                               const BoundBox bounds[4],
                               const int child[4],
                               const uint visibility[4])
{
  const int4 data[BVH_NODE_SIZE] = {
      make_int4(visibility[0] & ~PATH_RAY_VISIBILITY_NODE_UNALIGNED,
                visibility[1] & ~PATH_RAY_VISIBILITY_NODE_UNALIGNED,
                visibility[2] & ~PATH_RAY_VISIBILITY_NODE_UNALIGNED,
                visibility[3] & ~PATH_RAY_VISIBILITY_NODE_UNALIGNED),
      make_int4(child[0], child[1], child[2], child[3]),
      make_int4(__float_as_int(bounds[0].min.x),
                __float_as_int(bounds[1].min.x),
                __float_as_int(bounds[2].min.x),
                __float_as_int(bounds[3].min.x)),
      make_int4(__float_as_int(bounds[0].max.x),
                __float_as_int(bounds[1].max.x),
                __float_as_int(bounds[2].max.x),
                __float_as_int(bounds[3].max.x)),
      make_int4(__float_as_int(bounds[0].min.y),
                __float_as_int(bounds[1].min.y),
                __float_as_int(bounds[2].min.y),
                __float_as_int(bounds[3].min.y)),
      make_int4(__float_as_int(bounds[0].max.y),
                __float_as_int(bounds[1].max.y),
                __float_as_int(bounds[2].max.y),
                __float_as_int(bounds[3].max.y)),
      make_int4(__float_as_int(bounds[0].min.z),
                __float_as_int(bounds[1].min.z),
                __float_as_int(bounds[2].min.z),
                __float_as_int(bounds[3].min.z)),
      make_int4(__float_as_int(bounds[0].max.z),
                __float_as_int(bounds[1].max.z),
                __float_as_int(bounds[2].max.z),
                __float_as_int(bounds[3].max.z)),
  };

  std::copy_n(data, BVH_NODE_SIZE, dst);
}

static void write_unaligned_node(int4 *dst,
                                 const Transform &aligned_space0,
                                 const Transform &aligned_space1,
                                 const BoundBox &b0,
                                 const BoundBox &b1,
                                 const int c0,
                                 const int c1,
                                 const uint visibility0,
                                 const uint visibility1)
{
  int4 data[BVH_UNALIGNED_NODE_SIZE];
  const Transform space0 = BVHUnaligned::compute_node_transform(b0, aligned_space0);
  const Transform space1 = BVHUnaligned::compute_node_transform(b1, aligned_space1);
  data[0] = make_int4(visibility0 | PATH_RAY_VISIBILITY_NODE_UNALIGNED,
                      visibility1 | PATH_RAY_VISIBILITY_NODE_UNALIGNED,
                      c0,
                      c1);

  data[1] = __float4_as_int4(space0.x);
  data[2] = __float4_as_int4(space0.y);
  data[3] = __float4_as_int4(space0.z);
  data[4] = __float4_as_int4(space1.x);
  data[5] = __float4_as_int4(space1.y);
  data[6] = __float4_as_int4(space1.z);

  std::copy_n(data, BVH_UNALIGNED_NODE_SIZE, dst);
}

void BVH2::pack_leaf(const BVHStackEntry &e, const LeafNode *leaf)
{
  assert(e.idx + BVH_NODE_LEAF_SIZE <= pack.leaf_nodes.size());
  write_leaf_node(&pack.leaf_nodes[e.idx], leaf, pack.prim_index.data(), pack.prim_type.data());
}

void BVH2::pack_inner(const BVHStackEntry &e,
                      const BVHStackEntry children[4],
                      const int num_children)
{
  if (num_children == 2 && (children[0].node->is_unaligned || children[1].node->is_unaligned)) {
    pack_unaligned_inner(e, children[0], children[1]);
  }
  else {
    pack_aligned_inner(e, children, num_children);
  }
}

void BVH2::pack_aligned_inner(const BVHStackEntry &e,
                              const BVHStackEntry children[4],
                              const int num_children)
{
  BoundBox bounds[4];
  int child[4] = {0, 0, 0, 0};
  uint visibility[4] = {0, 0, 0, 0};
  for (int i = 0; i < num_children; ++i) {
    bounds[i] = children[i].node->bounds;
    child[i] = children[i].encodeIdx();
    visibility[i] = children[i].node->visibility;
  }
  for (int i = num_children; i < 4; ++i) {
    bounds[i] = BoundBox(zero_float3(), zero_float3());
  }
  pack_aligned_node(e.idx, bounds, child, visibility);
}

void BVH2::pack_aligned_node(const int idx,
                             const BoundBox bounds[4],
                             const int child[4],
                             const uint visibility[4])
{
  assert(idx + BVH_NODE_SIZE <= pack.nodes.size());
  for (int i = 0; i < 4; ++i) {
    assert(child[i] <= 0 || child[i] < pack.nodes.size());
  }
  write_aligned_node(&pack.nodes[idx], bounds, child, visibility);
}

void BVH2::pack_unaligned_inner(const BVHStackEntry &e,
                                const BVHStackEntry &e0,
                                const BVHStackEntry &e1)
{
  pack_unaligned_node(e.idx,
                      e0.node->get_aligned_space(),
                      e1.node->get_aligned_space(),
                      e0.node->bounds,
                      e1.node->bounds,
                      e0.encodeIdx(),
                      e1.encodeIdx(),
                      e0.node->visibility,
                      e1.node->visibility);
}

void BVH2::pack_unaligned_node(const int idx,
                               const Transform &aligned_space0,
                               const Transform &aligned_space1,
                               const BoundBox &b0,
                               const BoundBox &b1,
                               int c0,
                               int c1,
                               uint visibility0,
                               uint visibility1)
{
  assert(idx + BVH_UNALIGNED_NODE_SIZE <= pack.nodes.size());
  assert(c0 < 0 || c0 < pack.nodes.size());
  assert(c1 < 0 || c1 < pack.nodes.size());
  write_unaligned_node(
      &pack.nodes[idx], aligned_space0, aligned_space1, b0, b1, c0, c1, visibility0, visibility1);
}

void BVH2::pack_nodes(const BVHNode *root)
{
  /* Single-pass BVH4 collapse-and-pack directly from the binary BVH tree without
   * mutating/deleting InnerNodes in widen_children_nodes or pre-counting via getSubtreeSize(). */
  pack.nodes.clear();
  pack.leaf_nodes.clear();

  const size_t prim_count = pack.prim_index.size();
  std::vector<int4> tmp_nodes;
  std::vector<int4> tmp_leaf_nodes;
  tmp_nodes.reserve(std::max<size_t>(64, prim_count * 4));
  tmp_leaf_nodes.reserve(std::max<size_t>(16, prim_count));

  const bool check_unaligned = params.use_unaligned_nodes;
  auto is_unaligned_inner = [&](const BVHNode *node) {
    return check_unaligned && node->has_unaligned();
  };
  auto can_collapse = [&](const BVHNode *node) {
    return !node->is_leaf() && (!check_unaligned || (!node->is_unaligned && !node->has_unaligned()));
  };

  size_t nextNodeIdx = 0;
  size_t nextLeafNodeIdx = 0;

  vector<BVHStackEntry> stack;
  stack.reserve(BVHParams::MAX_DEPTH * 4);
  if (root->is_leaf()) {
    stack.push_back(BVHStackEntry(root, nextLeafNodeIdx++));
    tmp_leaf_nodes.resize(nextLeafNodeIdx * BVH_NODE_LEAF_SIZE);
  }
  else {
    stack.push_back(BVHStackEntry(root, nextNodeIdx));
    nextNodeIdx += is_unaligned_inner(root) ? BVH_UNALIGNED_NODE_SIZE : BVH_NODE_SIZE;
    tmp_nodes.resize(nextNodeIdx);
  }

  const int *prim_index_data = pack.prim_index.data();
  const int *prim_type_data = pack.prim_type.data();

  while (!stack.empty()) {
    const BVHStackEntry e = stack.back();
    stack.pop_back();

    if (e.node->is_leaf()) {
      const LeafNode *leaf = reinterpret_cast<const LeafNode *>(e.node);
      write_leaf_node(
          &tmp_leaf_nodes[e.idx * BVH_NODE_LEAF_SIZE], leaf, prim_index_data, prim_type_data);
    }
    else {
      const BVHNode *ch_nodes[4] = {e.node->get_child(0), e.node->get_child(1), nullptr, nullptr};
      int num_children = 2;

      if (!check_unaligned || (!e.node->is_unaligned && !e.node->has_unaligned())) {
        while (num_children < 4) {
          int best_i = -1;
          float best_area = -1.0f;
          for (int i = 0; i < num_children; ++i) {
            if (can_collapse(ch_nodes[i])) {
              const float area = ch_nodes[i]->bounds.half_area();
              if (area > best_area) {
                best_area = area;
                best_i = i;
              }
            }
          }
          if (best_i < 0) {
            break;
          }
          const BVHNode *collapsed = ch_nodes[best_i];
          ch_nodes[best_i] = collapsed->get_child(0);
          ch_nodes[num_children++] = collapsed->get_child(1);
        }
      }

      BVHStackEntry child_entries[4];
      for (int i = 0; i < num_children; ++i) {
        const BVHNode *ch = ch_nodes[i];
        int idx;
        if (ch->is_leaf()) {
          idx = static_cast<int>(nextLeafNodeIdx++);
        }
        else {
          idx = static_cast<int>(nextNodeIdx);
          nextNodeIdx += is_unaligned_inner(ch) ? BVH_UNALIGNED_NODE_SIZE : BVH_NODE_SIZE;
        }
        child_entries[i] = BVHStackEntry(ch, idx);
      }

      if (nextNodeIdx > tmp_nodes.size()) {
        tmp_nodes.resize(nextNodeIdx);
      }
      if (nextLeafNodeIdx * BVH_NODE_LEAF_SIZE > tmp_leaf_nodes.size()) {
        tmp_leaf_nodes.resize(nextLeafNodeIdx * BVH_NODE_LEAF_SIZE);
      }

      if (num_children == 2 && (ch_nodes[0]->is_unaligned || ch_nodes[1]->is_unaligned)) {
        write_unaligned_node(&tmp_nodes[e.idx],
                             ch_nodes[0]->get_aligned_space(),
                             ch_nodes[1]->get_aligned_space(),
                             ch_nodes[0]->bounds,
                             ch_nodes[1]->bounds,
                             child_entries[0].encodeIdx(),
                             child_entries[1].encodeIdx(),
                             ch_nodes[0]->visibility,
                             ch_nodes[1]->visibility);
      }
      else {
        BoundBox bounds[4];
        int child[4] = {0, 0, 0, 0};
        uint visibility[4] = {0, 0, 0, 0};
        for (int i = 0; i < num_children; ++i) {
          bounds[i] = ch_nodes[i]->bounds;
          child[i] = child_entries[i].encodeIdx();
          visibility[i] = ch_nodes[i]->visibility;
        }
        for (int i = num_children; i < 4; ++i) {
          bounds[i] = BoundBox(zero_float3(), zero_float3());
        }
        write_aligned_node(&tmp_nodes[e.idx], bounds, child, visibility);
      }

      for (int i = 0; i < num_children; ++i) {
        stack.push_back(child_entries[i]);
      }
    }
  }

  if (params.top_level) {
    pack_instances(tmp_nodes.size(), tmp_leaf_nodes.size());
  }
  else {
    pack.nodes.resize(tmp_nodes.size());
    pack.leaf_nodes.resize(tmp_leaf_nodes.size());
  }

  if (!tmp_nodes.empty()) {
    if (tmp_nodes.size() >= 16384) {
      parallel_for(blocked_range<size_t>(0, tmp_nodes.size(), 8192),
                   [&](const blocked_range<size_t> &r) {
                     std::copy_n(tmp_nodes.data() + r.begin(),
                                 r.end() - r.begin(),
                                 pack.nodes.data() + r.begin());
                   });
    }
    else {
      std::copy_n(tmp_nodes.data(), tmp_nodes.size(), pack.nodes.data());
    }
  }
  if (!tmp_leaf_nodes.empty()) {
    if (tmp_leaf_nodes.size() >= 16384) {
      parallel_for(blocked_range<size_t>(0, tmp_leaf_nodes.size(), 8192),
                   [&](const blocked_range<size_t> &r) {
                     std::copy_n(tmp_leaf_nodes.data() + r.begin(),
                                 r.end() - r.begin(),
                                 pack.leaf_nodes.data() + r.begin());
                   });
    }
    else {
      std::copy_n(tmp_leaf_nodes.data(), tmp_leaf_nodes.size(), pack.leaf_nodes.data());
    }
  }

  /* root index to start traversal at, to handle case of single leaf node */
  pack.root_index = (root->is_leaf()) ? -1 : 0;
}

void BVH2::refit_nodes()
{
  assert(!params.top_level);

  BoundBox bbox = BoundBox::empty;
  uint visibility = 0;
  refit_node(0, (pack.root_index == -1) ? true : false, bbox, visibility);
}

void BVH2::refit_node(const int idx, bool leaf, BoundBox &bbox, uint &visibility)
{
  if (leaf) {
    /* refit leaf node */
    assert(idx + BVH_NODE_LEAF_SIZE <= pack.leaf_nodes.size());
    const int4 *data = &pack.leaf_nodes[idx];
    const int c0 = data[0].x;
    const int c1 = data[0].y;

    refit_primitives(c0, c1, bbox, visibility);

    /* TODO(sergey): De-duplicate with pack_leaf(). */
    int4 leaf_data[BVH_NODE_LEAF_SIZE];
    leaf_data[0].x = c0;
    leaf_data[0].y = c1;
    leaf_data[0].z = visibility;
    leaf_data[0].w = data[0].w;
    std::copy_n(leaf_data, BVH_NODE_LEAF_SIZE, &pack.leaf_nodes[idx]);
  }
  else {
    const int4 *data = &pack.nodes[idx];
    const bool is_unaligned = (data[0].x & PATH_RAY_VISIBILITY_NODE_UNALIGNED) != 0;
    if (is_unaligned) {
      assert(idx + BVH_UNALIGNED_NODE_SIZE <= pack.nodes.size());
      const int c0 = data[0].z;
      const int c1 = data[0].w;
      BoundBox bbox0 = BoundBox::empty;
      BoundBox bbox1 = BoundBox::empty;
      uint visibility0 = 0;
      uint visibility1 = 0;

      refit_node((c0 < 0) ? -c0 - 1 : c0, (c0 < 0), bbox0, visibility0);
      refit_node((c1 < 0) ? -c1 - 1 : c1, (c1 < 0), bbox1, visibility1);

      const Transform aligned_space = transform_identity();
      pack_unaligned_node(
          idx, aligned_space, aligned_space, bbox0, bbox1, c0, c1, visibility0, visibility1);

      bbox.grow(bbox0);
      bbox.grow(bbox1);
      visibility = visibility0 | visibility1;
    }
    else {
      assert(idx + BVH_NODE_SIZE <= pack.nodes.size());
      const int4 cidx = data[1];
      const int c[4] = {cidx.x, cidx.y, cidx.z, cidx.w};
      BoundBox child_bbox[4];
      uint child_vis[4] = {0, 0, 0, 0};
      visibility = 0;

      for (int i = 0; i < 4; ++i) {
        if (c[i] == 0) {
          child_bbox[i] = BoundBox(zero_float3(), zero_float3());
          continue;
        }
        child_bbox[i] = BoundBox::empty;
        refit_node((c[i] < 0) ? -c[i] - 1 : c[i], (c[i] < 0), child_bbox[i], child_vis[i]);
        bbox.grow(child_bbox[i]);
        visibility |= child_vis[i];
      }

      pack_aligned_node(idx, child_bbox, c, child_vis);
    }
  }
}

/* Refitting */

void BVH2::refit_primitives(const int start, const int end, BoundBox &bbox, uint &visibility)
{
  /* Refit range of primitives. */
  for (int prim = start; prim < end; prim++) {
    const int pidx = pack.prim_index[prim];
    const int tob = pack.prim_object[prim];
    Object *ob = objects[tob];

    if (pidx == -1) {
      /* Object instance. */
      bbox.grow(ob->bounds);
    }
    else {
      /* Primitives. */
      if (pack.prim_type[prim] & PRIMITIVE_CURVE) {
        /* Curves. */
        const Hair *hair = static_cast<const Hair *>(ob->get_geometry());
        const int prim_offset = (params.top_level) ? hair->prim_offset : 0;
        const Hair::Curve curve = hair->get_curve(pidx - prim_offset);
        const int k = PRIMITIVE_UNPACK_SEGMENT(pack.prim_type[prim]);

        curve.bounds_grow(k, hair->get_position(), hair->get_radius(), bbox);

        /* Motion curves. */
        if (hair->get_use_motion_blur()) {
          const Attribute *attr_P = hair->attributes.find(ATTR_STD_POSITION);
          const Attribute *attr_R = hair->attributes.find(ATTR_STD_RADIUS);

          if (attr_P->has_motion()) {
            for (int attr_step = 1; attr_step < attr_P->num_motion_steps(); attr_step++) {
              curve.bounds_grow(
                  k, attr_P->data<packed_float3>(attr_step), attr_R->data<float>(attr_step), bbox);
            }
          }
        }
      }
      else if (pack.prim_type[prim] & PRIMITIVE_ANY_POINT) {
        /* Points. */
        const PointCloud *pointcloud = static_cast<const PointCloud *>(ob->get_geometry());
        const int prim_offset = (params.top_level) ? pointcloud->prim_offset : 0;
        const packed_float3 *points = pointcloud->get_position();
        const float *radius = pointcloud->get_radius();
        const PointCloud::Point point = pointcloud->get_point(pidx - prim_offset);

        point.bounds_grow(points, radius, bbox);

        /* Motion points. */
        if (pointcloud->get_use_motion_blur()) {
          const Attribute *attr_P = pointcloud->attributes.find(ATTR_STD_POSITION);

          if (attr_P->has_motion()) {
            const Attribute *attr_R = pointcloud->attributes.find(ATTR_STD_RADIUS);
            for (int attr_step = 1; attr_step < attr_P->num_motion_steps(); attr_step++) {
              const float3 P = attr_P->data<packed_float3>(attr_step)[point.index];
              const float r = attr_R->data<float>(attr_step)[point.index];
              bbox.grow(P, r);
            }
          }
        }
      }
      else {
        assert(pack.prim_type[prim] & PRIMITIVE_TRIANGLE);

        /* Triangles. */
        const Mesh *mesh = static_cast<const Mesh *>(ob->get_geometry());
        const int prim_offset = (params.top_level) ? mesh->prim_offset : 0;
        const Mesh::Triangle triangle = mesh->get_triangle(pidx - prim_offset);
        const packed_float3 *vpos = mesh->get_position();

        triangle.bounds_grow(vpos, bbox);

        /* Motion triangles. */
        if (mesh->use_motion_blur) {
          const Attribute *attr_P = mesh->attributes.find(ATTR_STD_POSITION);

          if (attr_P->has_motion()) {
            for (int attr_step = 1; attr_step < attr_P->num_motion_steps(); attr_step++) {
              triangle.bounds_grow(attr_P->data<packed_float3>(attr_step), bbox);
            }
          }
        }
      }
    }
    visibility |= ob->visibility_for_tracing();
  }
}

/* Triangles */

void BVH2::pack_primitives()
{
  const size_t tidx_size = pack.prim_index.size();
  /* Reserve size for arrays. */
  pack.prim_visibility.clear();
  pack.prim_visibility.resize(tidx_size);
  /* Fill in all the arrays. */
  const int *prim_index_data = pack.prim_index.data();
  const int *prim_object_data = pack.prim_object.data();
  uint *prim_vis_data = pack.prim_visibility.data();
  Object *const *objects_data = objects.data();
  if (tidx_size >= 4096) {
    parallel_for(blocked_range<size_t>(0, tidx_size, 4096), [&](const blocked_range<size_t> &r) {
      for (size_t i = r.begin(); i < r.end(); ++i) {
        if (prim_index_data[i] != -1) {
          prim_vis_data[i] = objects_data[prim_object_data[i]]->visibility_for_tracing();
        }
        else {
          prim_vis_data[i] = 0;
        }
      }
    });
  }
  else {
    for (size_t i = 0; i < tidx_size; i++) {
      if (prim_index_data[i] != -1) {
        prim_vis_data[i] = objects_data[prim_object_data[i]]->visibility_for_tracing();
      }
      else {
        prim_vis_data[i] = 0;
      }
    }
  }
}

/* Pack Instances */

void BVH2::pack_instances(size_t nodes_size, size_t leaf_nodes_size)
{
  /* Adjust primitive index to point to the triangle in the global array, for
   * geometry with transform applied and already in the top level BVH.
   */
  const size_t top_prim_size = pack.prim_index.size();
  if (top_prim_size >= 4096) {
    int *prim_index_data = pack.prim_index.data();
    const int *prim_object_data = pack.prim_object.data();
    Object *const *objects_data = objects.data();
    parallel_for(blocked_range<size_t>(0, top_prim_size, 4096),
                 [&](const blocked_range<size_t> &r) {
                   for (size_t i = r.begin(); i < r.end(); ++i) {
                     if (prim_index_data[i] != -1) {
                       prim_index_data[i] +=
                           objects_data[prim_object_data[i]]->get_geometry()->prim_offset;
                     }
                   }
                 });
  }
  else {
    for (size_t i = 0; i < top_prim_size; i++) {
      if (pack.prim_index[i] != -1) {
        pack.prim_index[i] += objects[pack.prim_object[i]]->get_geometry()->prim_offset;
      }
    }
  }

  /* track offsets of instanced BVH data in global array */
  size_t prim_offset = pack.prim_index.size();
  size_t nodes_offset = nodes_size;
  size_t nodes_leaf_offset = leaf_nodes_size;

  /* clear array that gives the node indexes for instanced objects */
  pack.object_node.clear();

  /* reserve */
  size_t prim_index_size = pack.prim_index.size();

  size_t pack_prim_index_offset = prim_index_size;
  size_t pack_nodes_offset = nodes_size;
  size_t pack_leaf_nodes_offset = leaf_nodes_size;
  size_t object_offset = 0;

  for (Geometry *geom : geometry) {
    BVH2 *bvh = static_cast<BVH2 *>(geom->bvh.get());

    if (geom->need_build_bvh(params.bvh_layout)) {
      prim_index_size += bvh->pack.prim_index.size();
      nodes_size += bvh->pack.nodes.size();
      leaf_nodes_size += bvh->pack.leaf_nodes.size();
    }
  }

  pack.prim_index.resize(prim_index_size);
  pack.prim_type.resize(prim_index_size);
  pack.prim_object.resize(prim_index_size);
  pack.prim_visibility.resize(prim_index_size);
  pack.nodes.resize(nodes_size);
  pack.leaf_nodes.resize(leaf_nodes_size);
  pack.object_node.resize(objects.size());

  if (params.num_motion_curve_steps > 0 || params.num_motion_triangle_steps > 0 ||
      params.num_motion_point_steps > 0)
  {
    pack.prim_time.resize(prim_index_size);
  }

  int *pack_prim_index = (pack.prim_index.size()) ? pack.prim_index.data() : nullptr;
  int *pack_prim_type = (pack.prim_type.size()) ? pack.prim_type.data() : nullptr;
  int *pack_prim_object = (pack.prim_object.size()) ? pack.prim_object.data() : nullptr;
  uint *pack_prim_visibility = (pack.prim_visibility.size()) ? pack.prim_visibility.data() :
                                                               nullptr;
  int4 *pack_nodes = (pack.nodes.size()) ? pack.nodes.data() : nullptr;
  int4 *pack_leaf_nodes = (pack.leaf_nodes.size()) ? pack.leaf_nodes.data() : nullptr;
  float2 *pack_prim_time = (pack.prim_time.size()) ? pack.prim_time.data() : nullptr;

  unordered_map<Geometry *, int> geometry_map;
  geometry_map.reserve(geometry.size());

  struct InstanceMergeJob {
    BVH2 *bvh;
    size_t dst_prim;
    size_t dst_leaf;
    size_t dst_node;
    int noffset;
    int noffset_leaf;
    int prim_offset;
    int geom_prim_offset;
  };
  vector<InstanceMergeJob> merge_jobs;
  merge_jobs.reserve(geometry.size());

  /* Assign offsets and object_node mapping sequentially. */
  for (Object *ob : objects) {
    Geometry *geom = ob->get_geometry();

    if (!geom->need_build_bvh(params.bvh_layout)) {
      pack.object_node[object_offset++] = 0;
      continue;
    }

    const unordered_map<Geometry *, int>::iterator it = geometry_map.find(geom);
    if (it != geometry_map.end()) {
      pack.object_node[object_offset++] = it->second;
      continue;
    }

    BVH2 *bvh = static_cast<BVH2 *>(geom->bvh.get());

    const int noffset = nodes_offset;
    const int noffset_leaf = nodes_leaf_offset;
    const int geom_prim_offset = geom->prim_offset;

    const int obj_node = (bvh->pack.root_index == -1) ? (-noffset_leaf - 1) : noffset;
    pack.object_node[object_offset++] = obj_node;
    geometry_map[geom] = obj_node;

    merge_jobs.push_back({bvh,
                          pack_prim_index_offset,
                          pack_leaf_nodes_offset,
                          pack_nodes_offset,
                          noffset,
                          noffset_leaf,
                          (int)prim_offset,
                          geom_prim_offset});

    pack_prim_index_offset += bvh->pack.prim_index.size();
    pack_leaf_nodes_offset += bvh->pack.leaf_nodes.size();
    pack_nodes_offset += bvh->pack.nodes.size();
    nodes_offset += bvh->pack.nodes.size();
    nodes_leaf_offset += bvh->pack.leaf_nodes.size();
    prim_offset += bvh->pack.prim_index.size();
  }

  /* Merge and relocate all unique instanced geometry BVHs in parallel. */
  parallel_for(static_cast<size_t>(0), merge_jobs.size(), [&](const size_t jidx) {
    const InstanceMergeJob &job = merge_jobs[jidx];
    BVH2 *bvh = job.bvh;

    if (!bvh->pack.prim_index.empty()) {
      const size_t n = bvh->pack.prim_index.size();
      const int *src_idx = bvh->pack.prim_index.data();
      const int *src_type = bvh->pack.prim_type.data();
      const uint *src_vis = bvh->pack.prim_visibility.data();
      const float2 *src_time = bvh->pack.prim_time.size() ? bvh->pack.prim_time.data() : nullptr;
      const int gpo = job.geom_prim_offset;
      const size_t dst = job.dst_prim;
      for (size_t i = 0; i < n; i++) {
        pack_prim_index[dst + i] = src_idx[i] + gpo;
        pack_prim_type[dst + i] = src_type[i];
        pack_prim_visibility[dst + i] = src_vis[i];
        pack_prim_object[dst + i] = 0; /* unused for instances */
      }
      if (src_time != nullptr) {
        std::copy_n(src_time, n, pack_prim_time + dst);
      }
    }

    if (!bvh->pack.leaf_nodes.empty()) {
      const int4 *src_leaf = bvh->pack.leaf_nodes.data();
      const size_t n = bvh->pack.leaf_nodes.size();
      size_t dst = job.dst_leaf;
      const int poff = job.prim_offset;
      for (size_t i = 0; i < n; i += BVH_NODE_LEAF_SIZE) {
        int4 data = src_leaf[i];
        data.x += poff;
        data.y += poff;
        pack_leaf_nodes[dst] = data;
        for (int j = 1; j < BVH_NODE_LEAF_SIZE; ++j) {
          pack_leaf_nodes[dst + j] = src_leaf[i + j];
        }
        dst += BVH_NODE_LEAF_SIZE;
      }
    }

    if (!bvh->pack.nodes.empty()) {
      const int4 *bvh_nodes = bvh->pack.nodes.data();
      const size_t bvh_nodes_size = bvh->pack.nodes.size();
      size_t dst = job.dst_node;
      const int noffset = job.noffset;
      const int noffset_leaf = job.noffset_leaf;

      for (size_t i = 0; i < bvh_nodes_size;) {
        if (bvh_nodes[i].x & PATH_RAY_VISIBILITY_NODE_UNALIGNED) {
          const size_t nsize = BVH_UNALIGNED_NODE_SIZE;
          int4 data = bvh_nodes[i];
          data.z += (data.z < 0) ? -noffset_leaf : noffset;
          data.w += (data.w < 0) ? -noffset_leaf : noffset;
          pack_nodes[dst] = data;
          std::copy_n(&bvh_nodes[i + 1], nsize - 1, &pack_nodes[dst + 1]);
          dst += nsize;
          i += nsize;
        }
        else {
          const size_t nsize = BVH_NODE_SIZE;
          pack_nodes[dst + 0] = bvh_nodes[i + 0];
          int4 c = bvh_nodes[i + 1];
          if (c.x != 0) {
            c.x += (c.x < 0) ? -noffset_leaf : noffset;
          }
          if (c.y != 0) {
            c.y += (c.y < 0) ? -noffset_leaf : noffset;
          }
          if (c.z != 0) {
            c.z += (c.z < 0) ? -noffset_leaf : noffset;
          }
          if (c.w != 0) {
            c.w += (c.w < 0) ? -noffset_leaf : noffset;
          }
          pack_nodes[dst + 1] = c;
          std::copy_n(&bvh_nodes[i + 2], nsize - 2, &pack_nodes[dst + 2]);
          dst += nsize;
          i += nsize;
        }
      }
    }
  });
}

CCL_NAMESPACE_END
