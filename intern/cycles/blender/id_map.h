/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#include <cstring>

#include "scene/geometry.h"
#include "scene/scene.h"

#include "util/map.h"
#include "util/set.h"

namespace blender {
struct ID;
}

CCL_NAMESPACE_BEGIN

/* ID Map
 *
 * Utility class to map between Blender datablocks and Cycles data structures,
 * and keep track of recalc tags from the dependency graph. */

template<typename K, typename T, typename Flags = uint> class id_map {
 public:
  id_map(Scene *scene_) : scene(scene_) {}

  ~id_map()
  {
    set<T *> nodes;

    for (const auto &entry : b_map) {
      nodes.insert(entry.second);
    }

    scene->delete_nodes(nodes);
  }

  T *find(const K &key)
  {
    auto it = b_map.find(key);
    return (it != b_map.end()) ? it->second : nullptr;
  }

  void set_recalc(void *id_ptr)
  {
    b_recalc.insert(id_ptr);
  }

  bool check_recalc(const blender::ID *id)
  {
    return id && b_recalc.contains(id);
  }

  bool has_recalc()
  {
    return !(b_recalc.empty());
  }

  void pre_sync()
  {
    used_set.clear();
  }

  /* Add new data. */
  void add(const K &key, T *data)
  {
    assert(find(key) == nullptr);
    b_map.emplace(key, data);
    used(data);
  }

  /* Update existing data. */
  bool update(T *data, const blender::ID *id)
  {
    return update(data, id, id);
  }
  bool update(T *data, const blender::ID *id, const blender::ID *parent)
  {
    bool recalc = false;
    if (!b_recalc.empty()) {
      recalc = b_recalc.contains(id);
      if (parent && parent != id && !recalc) {
        recalc = b_recalc.contains(parent);
      }
    }
    used(data);
    return recalc;
  }

  /* Combined add and update as needed. */
  bool add_or_update(T **r_data, const blender::ID *id)
  {
    return add_or_update(r_data, id, id, id);
  }
  bool add_or_update(T **r_data, const blender::ID *id, const K &key)
  {
    return add_or_update(r_data, id, id, key);
  }
  bool add_or_update(T **r_data, const blender::ID *id, const blender::ID *parent, const K &key)
  {
    auto [it, inserted] = b_map.try_emplace(key, nullptr);
    bool recalc;

    if (inserted) {
      /* Add data if it didn't exist yet. */
      T *data = scene->create_node<T>();
      it->second = data;
      used(data);
      recalc = true;
    }
    else {
      /* check if updated needed. */
      recalc = update(it->second, id, parent);
    }

    *r_data = it->second;
    return recalc;
  }

  /* Combined add or update for convenience. */

  bool is_used(const K &key)
  {
    T *data = find(key);
    return (data) ? used_set.find(data) != used_set.end() : false;
  }

  void used(T *data)
  {
    /* tag data as still in use */
    used_set.insert(data);
  }

  void set_default(T *data)
  {
    b_map[nullptr] = data;
  }

  void post_sync(bool do_delete = true)
  {
    if (do_delete && used_set.size() < b_map.size()) {
      set<T *> nodes_to_delete;
      for (auto jt = b_map.begin(); jt != b_map.end();) {
        if (!used_set.contains(jt->second)) {
          flags.erase(jt->second);
          nodes_to_delete.insert(jt->second);
          jt = b_map.erase(jt);
        }
        else {
          ++jt;
        }
      }

      if (!nodes_to_delete.empty()) {
        scene->delete_nodes(nodes_to_delete);
      }
    }

    used_set.clear();
    b_recalc.clear();
  }

  const unordered_map<K, T *> &key_to_scene_data()
  {
    return b_map;
  }

  bool test_flag(T *data, Flags val)
  {
    auto it = flags.find(data);
    return it != flags.end() && (it->second & (1 << val)) != 0;
  }

  void set_flag(T *data, Flags val)
  {
    flags[data] |= (1 << val);
  }

  void clear_flag(T *data, Flags val)
  {
    auto it = flags.find(data);
    if (it != flags.end()) {
      it->second &= ~(1 << val);

      if (it->second == 0) {
        flags.erase(it);
      }
    }
  }

 protected:
  unordered_map<K, T *> b_map;
  unordered_set<T *> used_set;
  unordered_map<T *, uint> flags;
  unordered_set<const void *> b_recalc;
  Scene *scene;
};

/* Object Key
 *
 * To uniquely identify instances, we use the parent, object and persistent instance ID.
 * We also export separate object for a mesh and its particle hair. */

enum { OBJECT_PERSISTENT_ID_SIZE = 8 /* MAX_DUPLI_RECUR in Blender. */ };

struct ObjectKey {
  void *parent;
  int id[OBJECT_PERSISTENT_ID_SIZE];
  void *ob;
  bool use_particle_hair;

  ObjectKey(void *parent_,
            const int id_[OBJECT_PERSISTENT_ID_SIZE],
            void *ob_,
            bool use_particle_hair_)
      : parent(parent_), ob(ob_), use_particle_hair(use_particle_hair_)
  {
    if (id_) {
      memcpy(id, id_, sizeof(id));
    }
    else {
      memset(id, 0, sizeof(id));
    }
  }

  bool operator==(const ObjectKey &k) const
  {
    return ob == k.ob && parent == k.parent && use_particle_hair == k.use_particle_hair &&
           memcmp(id, k.id, sizeof(id)) == 0;
  }

  bool operator<(const ObjectKey &k) const
  {
    if (ob < k.ob) {
      return true;
    }
    if (ob == k.ob) {
      if (parent < k.parent) {
        return true;
      }
      if (parent == k.parent) {
        if (use_particle_hair < k.use_particle_hair) {
          return true;
        }
        if (use_particle_hair == k.use_particle_hair) {
          return memcmp(id, k.id, sizeof(id)) < 0;
        }
      }
    }

    return false;
  }
};

/* Geometry Key
 *
 * We export separate geometry for a mesh and its particle hair, so key needs to
 * distinguish between them. */

struct GeometryKey {
  void *id;
  Geometry::Type geometry_type;

  GeometryKey(void *id, Geometry::Type geometry_type) : id(id), geometry_type(geometry_type) {}

  bool operator==(const GeometryKey &k) const
  {
    return id == k.id && geometry_type == k.geometry_type;
  }

  bool operator<(const GeometryKey &k) const
  {
    if (id < k.id) {
      return true;
    }
    if (id == k.id) {
      if (geometry_type < k.geometry_type) {
        return true;
      }
    }

    return false;
  }
};

/* Particle System Key */

struct ParticleSystemKey {
  void *ob;
  int id[OBJECT_PERSISTENT_ID_SIZE];

  ParticleSystemKey(void *ob_, const int id_[OBJECT_PERSISTENT_ID_SIZE]) : ob(ob_)
  {
    if (id_) {
      memcpy(id, id_, sizeof(id));
    }
    else {
      memset(id, 0, sizeof(id));
    }
  }

  bool operator==(const ParticleSystemKey &k) const
  {
    return ob == k.ob &&
           memcmp(id + 1, k.id + 1, sizeof(int) * (OBJECT_PERSISTENT_ID_SIZE - 1)) == 0;
  }

  bool operator<(const ParticleSystemKey &k) const
  {
    /* first id is particle index, we don't compare that */
    if (ob < k.ob) {
      return true;
    }
    if (ob == k.ob) {
      return memcmp(id + 1, k.id + 1, sizeof(int) * (OBJECT_PERSISTENT_ID_SIZE - 1)) < 0;
    }

    return false;
  }
};

CCL_NAMESPACE_END

namespace std {

template<> struct hash<ccl::ObjectKey> {
  size_t operator()(const ccl::ObjectKey &k) const noexcept
  {
    size_t h = hash<void *>{}(k.ob) ^ (hash<void *>{}(k.parent) * 0x9e3779b97f4a7c15ULL);
    h ^= static_cast<size_t>(k.use_particle_hair) * 0xbf58476d1ce4e5b9ULL;
    for (int i = 0; i < ccl::OBJECT_PERSISTENT_ID_SIZE; ++i) {
      h ^= static_cast<size_t>(static_cast<uint32_t>(k.id[i])) + 0x9e3779b97f4a7c15ULL +
           (h << 6) + (h >> 2);
    }
    return h;
  }
};

template<> struct hash<ccl::GeometryKey> {
  size_t operator()(const ccl::GeometryKey &k) const noexcept
  {
    return hash<void *>{}(k.id) ^ (static_cast<size_t>(k.geometry_type) * 0x9e3779b97f4a7c15ULL);
  }
};

template<> struct hash<ccl::ParticleSystemKey> {
  size_t operator()(const ccl::ParticleSystemKey &k) const noexcept
  {
    size_t h = hash<void *>{}(k.ob);
    for (int i = 1; i < ccl::OBJECT_PERSISTENT_ID_SIZE; ++i) {
      h ^= static_cast<size_t>(static_cast<uint32_t>(k.id[i])) + 0x9e3779b97f4a7c15ULL +
           (h << 6) + (h >> 2);
    }
    return h;
  }
};

}  // namespace std
