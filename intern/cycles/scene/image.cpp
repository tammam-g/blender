/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "device/device.h"
#include "device/queue.h"

#include "scene/devicescene.h"
#include "scene/image.h"
#include "scene/image_loader.h"
#include "scene/image_oiio.h"
#include "scene/image_vdb.h"
#include "scene/scene.h"
#include "scene/shader.h"
#include "scene/shader_graph.h"
#include "scene/shader_nodes.h"
#include "scene/stats.h"

#include "util/colorspace.h"
#include "util/debug.h"
#include "util/log.h"
#include "util/progress.h"
#include "util/task.h"
#include "util/types_image.h"

CCL_NAMESPACE_BEGIN

namespace {

/* Runs a function when going out of scope. */
template<typename Func> class ScopeExit {
 public:
  explicit ScopeExit(Func func) : func_(std::move(func)) {}
  ~ScopeExit()
  {
    func_();
  }
  ScopeExit(const ScopeExit &) = delete;
  ScopeExit &operator=(const ScopeExit &) = delete;

 private:
  Func func_;
};

}  // namespace

/* Image Handle */

ImageHandle::ImageHandle() = default;

ImageHandle::ImageHandle(ImageTexture *image_texture, ImageManager *manager)
    : image_texture(image_texture), manager(manager)
{
  if (image_texture) {
    image_texture->users++;
  }
}

ImageHandle::ImageHandle(const ImageHandle &other)
    : image_texture(other.image_texture), manager(other.manager)
{
  if (image_texture) {
    image_texture->users++;
  }
}

ImageHandle::ImageHandle(ImageHandle &&other) noexcept
    : image_texture(other.image_texture), manager(other.manager)
{
  other.image_texture = nullptr;
  other.manager = nullptr;
}

ImageHandle &ImageHandle::operator=(const ImageHandle &other)
{
  clear();
  image_texture = other.image_texture;
  manager = other.manager;

  if (image_texture) {
    image_texture->users++;
  }

  return *this;
}

ImageHandle &ImageHandle::operator=(ImageHandle &&other) noexcept
{
  if (this != &other) {
    clear();
    image_texture = other.image_texture;
    manager = other.manager;
    other.image_texture = nullptr;
    other.manager = nullptr;
  }
  return *this;
}

ImageHandle::~ImageHandle()
{
  clear();
}

void ImageHandle::clear()
{
  /* Don't remove immediately, rather do it all together later on. one of
   * the reasons for this is that on shader changes we add and remove nodes
   * that use them, but we do not want to reload the image all the time. */
  if (image_texture) {
    assert(image_texture->users >= 1);
    image_texture->users--;
    if (image_texture->users == 0) {
      manager->tag_update();
    }
    image_texture = nullptr;
  }

  manager = nullptr;
}

bool ImageHandle::empty() const
{
  return image_texture == nullptr;
}

int ImageHandle::num_tiles() const
{
  if (image_texture && image_texture->type == ImageTexture::UDIM) {
    ImageUDIM *udim = static_cast<ImageUDIM *>(image_texture);
    return udim->tiles.size();
  }

  return 0;
}

ImageMetaData ImageHandle::metadata(Progress &progress)
{
  if (image_texture) {
    if (image_texture->type == ImageTexture::SINGLE) {
      ImageSingle *img = static_cast<ImageSingle *>(image_texture);
      manager->load_image_metadata(img, progress);
      const thread_scoped_lock image_lock(img->mutex);
      return img->metadata;
    }
    if (image_texture->type == ImageTexture::UDIM) {
      ImageUDIM *udim = static_cast<ImageUDIM *>(image_texture);
      return udim->tiles[0].second.metadata(progress);
    }
  }

  return ImageMetaData();
}

bool ImageHandle::all_udim_tiled(Progress &progress)
{
  if (image_texture && image_texture->type == ImageTexture::UDIM) {
    ImageUDIM *udim = static_cast<ImageUDIM *>(image_texture);
    for (auto &tile : udim->tiles) {
      if (!tile.second.metadata(progress).has_tiles_and_mipmaps) {
        return false;
      }
    }
    return true;
  }
  return metadata(progress).has_tiles_and_mipmaps;
}

int ImageHandle::kernel_id() const
{
  if (!image_texture) {
    return KERNEL_IMAGE_NONE;
  }
  if (image_texture->type == ImageTexture::SINGLE) {
    return static_cast<const ImageSingle *>(image_texture)->image_texture_id;
  }
  return static_cast<const ImageUDIM *>(image_texture)->id;
}

device_image *ImageHandle::vdb_image_memory() const
{
  if (image_texture == nullptr || image_texture->type != ImageTexture::SINGLE) {
    return nullptr;
  }

  ImageSingle *img = static_cast<ImageSingle *>(image_texture);
  return img->vdb_memory;
}

VDBImageLoader *ImageHandle::vdb_loader() const
{
  if (image_texture == nullptr || image_texture->type != ImageTexture::SINGLE) {
    return nullptr;
  }

  ImageSingle *img = static_cast<ImageSingle *>(image_texture);
  ImageLoader *loader = img->loader.get();
  if (loader == nullptr) {
    return nullptr;
  }

  if (loader->is_vdb_loader()) {
    return dynamic_cast<VDBImageLoader *>(loader);
  }

  return nullptr;
}

ImageManager *ImageHandle::get_manager() const
{
  return manager;
}

bool ImageHandle::operator==(const ImageHandle &other) const
{
  return image_texture == other.image_texture && manager == other.manager;
}

void ImageHandle::add_to_set(set<const ImageSingle *> &images) const
{
  if (empty()) {
    return;
  }

  if (image_texture->type == ImageTexture::SINGLE) {
    images.insert(static_cast<const ImageSingle *>(image_texture));
  }
  else {
    for (const auto &tile : static_cast<const ImageUDIM *>(image_texture)->tiles) {
      images.insert(static_cast<const ImageSingle *>(tile.second.image_texture));
    }
  }
}

/* Image Single */

ImageSingle::~ImageSingle() = default;

/* Image Manager */

ImageManager::ImageManager(const DeviceInfo & /*info*/, const SceneParams &params)
{
  use_texture_cache = params.use_texture_cache;
  auto_texture_cache = params.auto_texture_cache;
  texture_cache_path = params.texture_cache_path;
}

ImageManager::~ImageManager()
{
  device_preload_sync_wait(nullptr);
  device_preload_wait();
  for (ImageSingle *img : images) {
    assert(!img);
    (void)img;
  }
}

bool ImageManager::set_animation_frame_update(const int frame)
{
  if (frame != animation_frame) {
    const thread_scoped_lock device_lock(images_mutex);
    animation_frame = frame;

    for (ImageSingle *img : images) {
      if (img && img->params.animated) {
        return true;
      }
    }
  }

  return false;
}

void ImageManager::load_image_metadata(ImageSingle *img, Progress &progress)
{
  if (!img->need_metadata.load(std::memory_order_acquire)) {
    return;
  }

  const thread_scoped_lock image_lock(img->mutex);
  if (!img->need_metadata.load(std::memory_order_relaxed)) {
    return;
  }

  /* Isolate threading since we are holding a mutex lock and metadata loading
   * may involve multi-threading from e.g. the texture cache generation or host
   * application processing. */
  isolate_task([&]() {
    /* Change image to use tx file if supported. */
    bool metadata_incomplete = false;
    const ImageLoaderParams params = {.use_texture_cache = use_texture_cache,
                                      .auto_texture_cache = auto_texture_cache,
                                      .texture_cache_path = texture_cache_path,
                                      .colorspace = img->params.colorspace,
                                      .alpha_type = img->params.alpha_type,
                                      .load_failure_num = load_failure_num,
                                      .tx_failure_num = tx_failure_num,
                                      .metadata_incomplete = metadata_incomplete};

    ImageMetaData &metadata = img->metadata;
    metadata = ImageMetaData();
    metadata.colorspace = img->params.colorspace;

    if (img->loader->load_metadata(metadata, params, progress)) {
      assert(metadata.type != IMAGE_DATA_NUM_TYPES);
    }
    else {
      metadata.type = IMAGE_DATA_TYPE_BYTE4;
    }

    metadata.finalize(img->params.alpha_type);

    /* Load again next update if cancelled, tx generation might be incomplete. */
    if (!metadata_incomplete) {
      img->need_metadata.store(false, std::memory_order_release);
    }
  });
}

ImageHandle ImageManager::add_image(const string &filename, const ImageParams &params)
{
  ImageSingle *image = add_image_texture(make_unique<OIIOImageLoader>(filename), params, false);
  return ImageHandle(image, this);
}

ImageHandle ImageManager::add_image(const string &filename,
                                    const ImageParams &params,
                                    const array<int> &tiles)
{
  if (tiles.empty()) {
    return add_image(filename, params);
  }

  vector<std::pair<int, ImageHandle>> udim_tiles;
  for (const int tile : tiles) {
    string tile_filename = filename;

    /* Since we don't have information about the exact tile format used in this code location,
     * just attempt all replacement patterns that Blender supports. */
    string_replace(tile_filename, "<UDIM>", string_printf("%04d", tile));

    const int u = ((tile - 1001) % 10);
    const int v = ((tile - 1001) / 10);
    string_replace(tile_filename, "<UVTILE>", string_printf("u%d_v%d", u + 1, v + 1));

    ImageSingle *image = add_image_texture(
        make_unique<OIIOImageLoader>(tile_filename), params, false);
    udim_tiles.emplace_back(tile, ImageHandle(image, this));
  }

  ImageUDIM *udim = add_image_texture(std::move(udim_tiles));
  return ImageHandle(udim, this);
}

ImageHandle ImageManager::add_image(unique_ptr<ImageLoader> &&loader,
                                    const ImageParams &params,
                                    const bool builtin)
{
  ImageSingle *image = add_image_texture(std::move(loader), params, builtin);
  return ImageHandle(image, this);
}

ImageHandle ImageManager::add_image(vector<unique_ptr<ImageLoader>> &&loaders,
                                    const ImageParams &params)
{
  vector<std::pair<int, ImageHandle>> udim_tiles;

  for (unique_ptr<ImageLoader> &loader : loaders) {
    unique_ptr<ImageLoader> local_loader;
    std::swap(loader, local_loader);
    ImageSingle *image = add_image_texture(std::move(local_loader), params, true);
    udim_tiles.emplace_back(image->loader->get_tile_number(), ImageHandle(image, this));
  }

  ImageUDIM *udim = add_image_texture(std::move(udim_tiles));
  return ImageHandle(udim, this);
}

/* ImageManager */

ImageSingle *ImageManager::add_image_texture(unique_ptr<ImageLoader> &&loader,
                                             const ImageParams &params,
                                             const bool builtin)
{
  const thread_scoped_lock device_lock(images_mutex);

  /* Find existing image. */
  size_t image_texture_id;
  for (image_texture_id = 0; image_texture_id < images.size(); image_texture_id++) {
    ImageSingle *img = images[image_texture_id];
    if (img && ImageLoader::equals(img->loader.get(), loader.get()) && img->params == params) {
      return img;
    }
  }

  /* Find free image_texture_id. */
  for (image_texture_id = 0; image_texture_id < images.size(); image_texture_id++) {
    if (!images[image_texture_id]) {
      break;
    }
  }

  if (image_texture_id == images.size()) {
    images.resize(images.size() + 1);
  }

  /* Add new image. */
  unique_ptr<ImageSingle> img = make_unique<ImageSingle>();
  img->type = ImageTexture::SINGLE;
  img->image_texture_id = image_texture_id;
  img->params = params;
  img->loader = std::move(loader);
  img->builtin = builtin;

  images.replace(image_texture_id, std::move(img));

  tag_update();

  return images[image_texture_id];
}

ImageUDIM *ImageManager::add_image_texture(vector<std::pair<int, ImageHandle>> &&tiles)
{
  const thread_scoped_lock device_lock(images_mutex);

  /* Find existing UDIM. */
  size_t image_texture_id;
  for (image_texture_id = 0; image_texture_id < image_udims.size(); image_texture_id++) {
    ImageUDIM *udim = image_udims[image_texture_id];
    if (udim && udim->tiles == tiles) {
      return udim;
    }
  }

  /* Find free image_texture_id. */
  for (image_texture_id = 0; image_texture_id < image_udims.size(); image_texture_id++) {
    if (!image_udims[image_texture_id]) {
      break;
    }
  }

  if (image_texture_id == image_udims.size()) {
    image_udims.resize(image_udims.size() + 1);
  }

  /* Add new image. */
  unique_ptr<ImageUDIM> img = make_unique<ImageUDIM>();
  img->type = ImageTexture::UDIM;
  img->id = -num_udim_tiles - 1;
  img->tiles = std::move(tiles);

  num_udim_tiles += img->tiles.size() + 1;

  image_udims.replace(image_texture_id, std::move(img));

  tag_update();

  return image_udims[image_texture_id];
}

void ImageManager::device_resize_image_textures(Scene *scene)
{
  const thread_scoped_lock device_lock(device_mutex);
  DeviceScene &dscene = scene->dscene;

  if (dscene.image_textures.size() < images.size()) {
    dscene.image_textures.resize(images.size());
  }
}

void ImageManager::device_copy_image_textures(Device *device, Scene *scene)
{
  image_cache.copy_to_device(scene->dscene);

  const thread_scoped_lock device_lock(device_mutex);
  DeviceScene &dscene = scene->dscene;

  dscene.image_textures.copy_to_device_if_modified();
  dscene.image_texture_udims.copy_to_device_if_modified();

  dscene.image_textures.clear_modified();
  dscene.image_texture_udims.clear_modified();

  device->set_image_cache_func(
      [this, device, scene](size_t image_texture_id,
                            int miplevel,
                            int x,
                            int y,
                            KernelTileDescriptor &tile_descriptor) {
        this->device_cpu_load_requested(
            device, scene, image_texture_id, miplevel, x, y, tile_descriptor);
      },
      [this, device, scene](DeviceQueue &queue) {
        this->device_gpu_load_requested(device, queue, scene);
      });
}

void ImageManager::device_load_image(Device *device,
                                     Scene *scene,
                                     const size_t image_texture_id,
                                     Progress &progress)
{
  if (progress.get_cancel()) {
    return;
  }

  ImageSingle *img = images[image_texture_id];

  progress.set_status("Updating Images", "Loading " + img->loader->name());

  load_image_metadata(img, progress);

  /* Metadata may be incomplete if cancelled, don't load pixels then. */
  if (progress.get_cancel()) {
    return;
  }

  KernelImageTexture tex;
  tex.width = img->metadata.width;
  tex.height = img->metadata.height;
  tex.interpolation = img->params.interpolation;
  tex.extension = img->params.extension;
  tex.use_transform_3d = img->metadata.use_transform_3d;
  tex.transform_3d = img->metadata.transform_3d;
  tex.average_color = img->metadata.average_color;

  int max_dim = std::max(img->metadata.width, img->metadata.height);

  if (use_texture_cache && img->metadata.has_tiles_and_mipmaps && img->metadata.tile_size) {
    /* Apply texture size limit by skipping the highest mip levels. */
    const int texture_limit = scene->params.texture_limit;
    img->miplevel_offset = 0;
    while (texture_limit > 0 && max_dim > texture_limit) {
      img->miplevel_offset++;
      tex.width = std::max(1, tex.width / 2);
      tex.height = std::max(1, tex.height / 2);
      max_dim /= 2;
    }
    image_cache.load_image_tiled(img->metadata, tex);
  }
  else {
    /* Compute texture resolution scale factor from texture size limit. */
    float texture_resolution = scene->params.texture_resolution;
    const int texture_limit = scene->params.texture_limit;
    if (texture_limit > 0 && max_dim > texture_limit) {
      texture_resolution = std::min(texture_resolution, float(texture_limit) / float(max_dim));
    }
    img->vdb_memory = image_cache.load_image_full(
        *device, *img->loader, img->metadata, texture_resolution, tex);
  }

  /* Update image texture device data. */
  scene->dscene.image_textures[image_texture_id] = tex;
  scene->dscene.image_textures.tag_modified();

  /* Cleanup memory in image loader. */
  img->loader->cleanup();
  img->need_load.store(false, std::memory_order_release);
}

void ImageManager::device_load_tiled_descriptors(Scene *scene)
{
  DeviceScene &dscene = scene->dscene;
  image_cache.load_image_tiled_descriptors(
      dscene, {dscene.image_textures.data(), dscene.image_textures.size()});
}

void ImageManager::device_free_image(Scene *scene, size_t image_texture_id)
{
  ImageSingle *img = images[image_texture_id];
  if (img == nullptr) {
    return;
  }

  if (!img->need_load) {
    const KernelImageTexture &tex = scene->dscene.image_textures[image_texture_id];
    image_cache.free_image(scene->dscene, tex);
  }

  images.steal(image_texture_id);
}

void ImageManager::device_cpu_load_requested(Device *device,
                                             Scene *scene,
                                             size_t image_texture_id,
                                             int miplevel,
                                             int x,
                                             int y,
                                             KernelTileDescriptor &tile_descriptor)
{
  /* Load the tile. */
  const ImageSingle *img = images[image_texture_id];
  const KernelImageTexture &tex = scene->dscene.image_textures[image_texture_id];
  image_cache.load_requested_tile(*device,
                                  scene->dscene,
                                  tex,
                                  tile_descriptor,
                                  miplevel,
                                  x,
                                  y,
                                  *img->loader,
                                  img->metadata,
                                  img->miplevel_offset);
}

void ImageManager::device_gpu_load_requested(Device *device, DeviceQueue &queue, Scene *scene)
{
  DeviceScene &dscene = scene->dscene;

  /* Copy tile access state from the device, using either the storage or just a pointer to
   * existing allocation for unified memory. */
  vector<uint8_t> local_storage;
  const uint8_t *access_state = reinterpret_cast<const uint8_t *>(
      queue.copy_from_device_synchronized(dscene.image_texture_tile_access_state, local_storage));

  /* Load tiles requested by this device in parallel. */
  parallel_for(blocked_range<size_t>(0, images.size(), 1), [&](const blocked_range<size_t> &r) {
    for (size_t i = r.begin(); i != r.end(); i++) {
      if (images[i] && dscene.image_textures[i].tile_descriptor_offset != KERNEL_TILE_LOAD_NONE) {
        ImageSingle *img = images[i];
        image_cache.load_requested_tiles(*device,
                                         dscene,
                                         dscene.image_textures[i],
                                         *img->loader,
                                         img->metadata,
                                         img->miplevel_offset,
                                         access_state);
      }
    }
  });

  /* Copy data to just this GPU device, using the queue so it happens before kernel execution
   * without the need for another synchronize call. */
  image_cache.copy_to_device(dscene, queue);
}

void ImageManager::device_update_udims(Device * /*device*/, Scene *scene)
{
  const thread_scoped_lock device_lock(device_mutex);
  device_vector<KernelImageUDIM> &device_udims = scene->dscene.image_texture_udims;
  if (device_udims.size() == num_udim_tiles) {
    return;
  }

  device_udims.resize(num_udim_tiles);

  for (auto [udim_id, udim] : image_udims.enumerate()) {
    if (udim == nullptr) {
      continue;
    }

    if (udim->users == 0) {
      image_udims.replace(udim_id, nullptr);
    }
    else if (udim->need_load) {
      const uint udim_offset = -udim->id - 1;
      KernelImageUDIM *udim_data = device_udims.data() + udim_offset;

      udim_data[0] = KernelImageUDIM{.tile = int(udim->tiles.size()), .image_texture_id = 0};
      for (int i = 0; i < udim->tiles.size(); i++) {
        const auto &tile = udim->tiles[i];
        udim_data[i + 1] = KernelImageUDIM{.tile = tile.first,
                                           .image_texture_id = tile.second.kernel_id()};
      }
      udim->need_load = false;
    }
  }
}

void ImageManager::device_preload_sync_start(Device *device, Scene *scene, Progress &progress)
{
  device_preload_sync_wait(scene);
  if (device == nullptr || scene == nullptr) {
    return;
  }

  /* Pre-register reachable non-UDIM external texture nodes now (right after sync_shaders())
   * so external OIIO header reads and full CPU pixel decoding overlap with sync_objects_and_motion()
   * and GeometryManager instead of blocking ShaderManager::device_update() and ImageManager. */
  for (Shader *shader : scene->shaders) {
    if (!shader || !shader->graph) {
      continue;
    }
    ShaderNode *output = shader->graph->output();
    if (!output) {
      continue;
    }
    unordered_set<ShaderNode *> visited;
    vector<ShaderNode *> stack;
    stack.push_back(output);
    visited.insert(output);
    while (!stack.empty()) {
      ShaderNode *node = stack.back();
      stack.pop_back();
      if (node->type == ImageTextureNode::get_node_type()) {
        auto *img_node = static_cast<ImageTextureNode *>(node);
        if (img_node->handle.empty() && img_node->get_tiles().empty() &&
            !img_node->get_filename().empty())
        {
          img_node->handle = add_image(img_node->get_filename().string(),
                                       img_node->image_params());
        }
      }
      else if (node->type == EnvironmentTextureNode::get_node_type()) {
        auto *env_node = static_cast<EnvironmentTextureNode *>(node);
        if (env_node->handle.empty() && !env_node->get_filename().empty()) {
          env_node->handle = add_image(env_node->get_filename().string(),
                                       env_node->image_params());
        }
      }
      for (ShaderInput *in : node->inputs) {
        if (in->link && in->link->parent && visited.insert(in->link->parent).second) {
          stack.push_back(in->link->parent);
        }
      }
    }
  }

  if (!need_update()) {
    return;
  }

  vector<std::pair<size_t, ImageSingle *>> preload_tasks;
  {
    const thread_scoped_lock lock(images_mutex);
    for (auto [image_texture_id, img] : images.enumerate()) {
      if (!img || img->users == 0 || !img->need_load || !img->loader ||
          img->loader->is_vdb_loader())
      {
        continue;
      }
      preload_tasks.emplace_back(image_texture_id, img);
      sync_preload_ids_.insert(image_texture_id);
    }
  }

  if (preload_tasks.empty()) {
    return;
  }

  {
    const thread_scoped_lock result_lock(sync_preload_result_mutex_);
    sync_preload_results_.assign(preload_tasks.size(), SyncPreloadResult{});
    sync_preload_index_.clear();
    for (size_t idx = 0; idx < preload_tasks.size(); ++idx) {
      sync_preload_index_[preload_tasks[idx].first] = idx;
    }
  }
  const float texture_resolution_param = scene->params.texture_resolution;
  const int texture_limit = scene->params.texture_limit;

  sync_preload_pool_ = make_unique<TaskPool>();

  /* Decode both packed/builtin and external OIIO images into host ImageCache buffers in
   * parallel with sync_objects_and_motion() and GeometryManager::device_update().
   * Worker threads only write into their dedicated sync_preload_results_[idx] slots and never
   * touch scene->dscene or invoke GPU calls. */
  for (size_t idx = 0; idx < preload_tasks.size(); ++idx) {
    const size_t image_texture_id = preload_tasks[idx].first;
    ImageSingle *img = preload_tasks[idx].second;
    sync_preload_pool_->push([this,
                              device,
                              img,
                              idx,
                              image_texture_id,
                              texture_resolution_param,
                              texture_limit,
                              &progress] {
      /* Signal waiters for this image on every exit path. */
      KernelImageTexture tex;
      bool valid = false;
      const ScopeExit finish([this, idx, image_texture_id, &tex, &valid] {
        {
          const thread_scoped_lock result_lock(sync_preload_result_mutex_);
          sync_preload_results_[idx].id = image_texture_id;
          sync_preload_results_[idx].tex = tex;
          sync_preload_results_[idx].valid = valid;
          sync_preload_results_[idx].done = true;
        }
        sync_preload_result_cond_.notify_all();
      });

      if (progress.get_cancel()) {
        return;
      }
      progress.set_status("Updating Images", "Loading " + img->loader->name());
      load_image_metadata(img, progress);
      if (progress.get_cancel()) {
        return;
      }

      tex.width = img->metadata.width;
      tex.height = img->metadata.height;
      tex.interpolation = img->params.interpolation;
      tex.extension = img->params.extension;
      tex.use_transform_3d = img->metadata.use_transform_3d;
      tex.transform_3d = img->metadata.transform_3d;
      tex.average_color = img->metadata.average_color;

      int miplevel_offset = 0;
      device_image *vdb_memory = nullptr;
      int max_dim = std::max(img->metadata.width, img->metadata.height);
      if (use_texture_cache && img->metadata.has_tiles_and_mipmaps && img->metadata.tile_size) {
        while (texture_limit > 0 && max_dim > texture_limit) {
          miplevel_offset++;
          tex.width = std::max(1, tex.width / 2);
          tex.height = std::max(1, tex.height / 2);
          max_dim /= 2;
        }
        image_cache.load_image_tiled(img->metadata, tex);
      }
      else {
        float texture_resolution = texture_resolution_param;
        if (texture_limit > 0 && max_dim > texture_limit) {
          texture_resolution = std::min(texture_resolution,
                                        float(texture_limit) / float(max_dim));
        }
        vdb_memory = image_cache.load_image_full(
            *device, *img->loader, img->metadata, texture_resolution, tex);
      }

      {
        const thread_scoped_lock image_lock(img->mutex);
        img->miplevel_offset = miplevel_offset;
        img->vdb_memory = vdb_memory;
        img->loader->cleanup();
        img->need_load.store(false, std::memory_order_release);
      }
      valid = true;
    });
  }
}

void ImageManager::wait_sync_preload_tasks()
{
  /* Wait for the tasks without joining the pool, so that the session thread is not blocked
   * from using the images that already finished. */
  thread_scoped_lock result_lock(sync_preload_result_mutex_);
  sync_preload_result_cond_.wait(result_lock, [this] {
    for (const SyncPreloadResult &res : sync_preload_results_) {
      if (!res.done) {
        return false;
      }
    }
    return true;
  });
}

bool ImageManager::has_unstarted_builtin_images() const
{
  for (auto [image_texture_id, img] : images.enumerate()) {
    if (img && img->users > 0 && img->builtin &&
        !sync_preload_ids_.contains(image_texture_id) && img->need_load)
    {
      return true;
    }
  }
  return false;
}

bool ImageManager::device_preload_sync_wait(Scene *scene)
{
  const thread_scoped_lock lock(sync_preload_join_mutex_);
  if (sync_preload_pool_) {
    sync_preload_pool_->wait_work();
    sync_preload_pool_.reset();
  }

  const thread_scoped_lock result_lock(sync_preload_result_mutex_);
  bool any_written = false;
  if (scene != nullptr && !sync_preload_results_.empty()) {
    device_resize_image_textures(scene);
    for (const SyncPreloadResult &res : sync_preload_results_) {
      if (res.valid && res.id < scene->dscene.image_textures.size()) {
        scene->dscene.image_textures[res.id] = res.tex;
        any_written = true;
      }
    }
    if (any_written) {
      scene->dscene.image_textures.tag_modified();
    }
  }
  sync_preload_results_.clear();
  sync_preload_ids_.clear();
  sync_preload_index_.clear();
  return any_written;
}

void ImageManager::device_preload_sync_wait_images(Scene *scene,
                                                   const set<const ImageSingle *> &images)
{
  const thread_scoped_lock lock(sync_preload_join_mutex_);
  if (!sync_preload_pool_ || sync_preload_results_.empty()) {
    return;
  }

  device_resize_image_textures(scene);

  thread_scoped_lock result_lock(sync_preload_result_mutex_);
  bool any_written = false;
  for (const ImageSingle *img : images) {
    const auto it = sync_preload_index_.find(img->image_texture_id);
    if (it == sync_preload_index_.end()) {
      continue;
    }
    const SyncPreloadResult &res = sync_preload_results_[it->second];
    sync_preload_result_cond_.wait(result_lock, [&res] { return res.done; });
    if (res.valid && res.id < scene->dscene.image_textures.size()) {
      scene->dscene.image_textures[res.id] = res.tex;
      any_written = true;
    }
  }
  if (any_written) {
    scene->dscene.image_textures.tag_modified();
  }
}

void ImageManager::device_preload_start(Device *device, Scene *scene, Progress &progress)
{
  if (!need_update()) {
    return;
  }

  device_preload_wait();

  /* Check whether any images not already being decoded by sync_preload_pool_ need loading. */
  bool any_to_load = false;
  for (auto [image_texture_id, img] : images.enumerate()) {
    if (img && img->users > 0 && !sync_preload_ids_.contains(image_texture_id) && img->need_load) {
      any_to_load = true;
      break;
    }
  }
  if (!any_to_load) {
    return;
  }

  /* Set mip bias for tiled images based on texture resolution. */
  KernelImage *kimage = &scene->dscene.data.image;
  kimage->mip_bias = (scene->params.texture_resolution < 1.0f) ?
                         -log2f(scene->params.texture_resolution) :
                         0.0f;

  /* Prepare UDIM and image_textures arrays on the calling thread before launching workers. */
  device_update_udims(device, scene);
  device_resize_image_textures(scene);

  preload_pool_ = make_unique<TaskPool>();
  for (auto [image_texture_id, img] : images.enumerate()) {
    if (sync_preload_ids_.contains(image_texture_id)) {
      continue;
    }
    if (img && img->users == 0) {
      device_free_image(scene, image_texture_id);
    }
    else if (img && img->need_load) {
      preload_pool_->push([this, device, scene, image_texture_id, &progress] {
        device_load_image(device, scene, image_texture_id, progress);
      });
    }
  }
}

void ImageManager::device_preload_wait()
{
  if (preload_pool_) {
    preload_pool_->wait_work();
    preload_pool_.reset();
  }
}

void ImageManager::device_update(Device *device, Scene *scene, Progress &progress)
{
  device_preload_wait();
  /* Preloaded images may still need their descriptors copied to the device. */
  const bool preloaded_images_written = device_preload_sync_wait(scene);

  if (!need_update() && !preloaded_images_written) {
    return;
  }

  const scoped_callback_timer timer([scene](double time) {
    if (scene->update_stats) {
      scene->update_stats->image.times.add_entry({"device_update", time});
    }
  });

  /* Set mip bias for tiled images based on texture resolution. */
  KernelImage *kimage = &scene->dscene.data.image;
  kimage->mip_bias = (scene->params.texture_resolution < 1.0f) ?
                         -log2f(scene->params.texture_resolution) :
                         0.0f;

  /* Update UDIM ids. */
  device_update_udims(device, scene);

  /* Resize devices arrays to match. */
  device_resize_image_textures(scene);

  /* Free and load images. */
  TaskPool pool;
  for (auto [image_texture_id, img] : images.enumerate()) {
    if (img && img->users == 0) {
      device_free_image(scene, image_texture_id);
    }
    else if (img && img->need_load) {
      pool.push([this, device, scene, image_texture_id, &progress] {
        device_load_image(device, scene, image_texture_id, progress);
      });
    }
  }

  pool.wait_work();
  device_load_tiled_descriptors(scene);
  report_failures();

  /* Copy device arrays. */
  device_copy_image_textures(device, scene);

  /* Load remaining images next update if cancelled. */
  if (!progress.get_cancel()) {
    need_update_ = false;
  }
}

void ImageManager::device_load_images(Device *device,
                                      Scene *scene,
                                      Progress &progress,
                                      const set<const ImageSingle *> &images)
{
  device_preload_wait();
  /* Only wait for the images needed here, other preloads can finish while the geometry is
   * processed. */
  device_preload_sync_wait_images(scene, images);

  /* Set mip bias for tiled images based on texture resolution. */
  KernelImage *kimage = &scene->dscene.data.image;
  kimage->mip_bias = (scene->params.texture_resolution < 1.0f) ?
                         -log2f(scene->params.texture_resolution) :
                         0.0f;

  /* Update UDIM ids. */
  device_update_udims(device, scene);

  /* Resize devices arrays to match number of images. */
  device_resize_image_textures(scene);

  /* Load handles. */
  TaskPool pool;
  for (const ImageSingle *img : images) {
    pool.push([this, device, scene, img, &progress] {
      assert(img != nullptr);
      if (img->users == 0) {
        device_free_image(scene, img->image_texture_id);
      }
      else if (img->need_load) {
        device_load_image(device, scene, img->image_texture_id, progress);
      }
    });
  }
  pool.wait_work();
  device_load_tiled_descriptors(scene);
  report_failures();

  /* Copy device arrays. */
  device_copy_image_textures(device, scene);
}

void ImageManager::device_load_builtin(Device *device, Scene *scene, Progress &progress)
{
  device_preload_sync_wait(scene);

  /* Load only builtin images, Blender needs this to load evaluated
   * scene data from depsgraph before it is freed. */
  if (!need_update()) {
    return;
  }

  device_resize_image_textures(scene);

  TaskPool pool;
  for (auto [image_texture_id, img] : images.enumerate()) {
    if (img && img->need_load && img->builtin) {
      pool.push([this, device, scene, image_texture_id, &progress] {
        device_load_image(device, scene, image_texture_id, progress);
      });
    }
  }

  pool.wait_work();
  device_load_tiled_descriptors(scene);
  report_failures();
}

void ImageManager::device_free_builtin(Scene *scene)
{
  device_preload_sync_wait(scene);
  image_udims.clear();
  for (auto [image_texture_id, img] : images.enumerate()) {
    if (img && img->builtin) {
      device_free_image(scene, image_texture_id);
    }
  }
}

void ImageManager::device_free(Scene *scene)
{
  device_preload_sync_wait(scene);
  device_preload_wait();
  image_udims.clear();
  for (auto [image_texture_id, img] : images.enumerate()) {
    device_free_image(scene, image_texture_id);
  }
  images.clear();
  image_cache.device_free(scene->dscene);
  scene->dscene.image_textures.free();
  scene->dscene.image_texture_udims.free();
}

void ImageManager::evict_unused(Device *device, Scene *scene)
{
  if (!DebugFlags().texture_cache.use_eviction) {
    return;
  }

  DeviceScene &dscene = scene->dscene;
  device_vector<uint8_t> &tile_access = dscene.image_texture_tile_access_state;

  if (tile_access.size() == 0) {
    return;
  }

  /* Read back tile access state from all devices and OR together. */
  device->mem_or_from_device(tile_access);

  image_cache.evict_unused(*device,
                           dscene,
                           {dscene.image_textures.data(), dscene.image_textures.size()},
                           tile_access.data());

  /* Reset access state on both host and device, so no more tiles are marked as used.
   * Any tile not marked as used before the next eviction cycle will be evicted. */
  memset(tile_access.data(), KERNEL_TILE_ACCESS_NONE, tile_access.size() * sizeof(uint8_t));
  tile_access.zero_to_device();
  tile_access.clear_modified();
  device_copy_image_textures(device, scene);
}

void ImageManager::collect_statistics(RenderStats *stats, Scene *scene)
{
  DeviceScene &dscene = scene->dscene;

  for (auto [image_texture_id, image] : images.enumerate()) {
    if (!image) {
      continue;
    }

    const KernelImageTexture &tex = dscene.image_textures[image_texture_id];

    if (tex.tile_descriptor_offset != KERNEL_TILE_LOAD_NONE) {
      /* Tiled image. */
      ImageTileStats tile_stats;
      tile_stats.name = image->loader->name();
      tile_stats.size = 0;

      image_cache.collect_statistics(dscene, tex, image->metadata, tile_stats);

      stats->image.tiled_images.push_back(tile_stats);
      stats->image.tiled_images_size += tile_stats.size;
    }
    else {
      /* Non-tiled image. */
      stats->image.full_images.add_entry(
          NamedSizeEntry(image->loader->name(), image->metadata.memory_size()));
    }
  }

  /* Add global overhead from device vectors. */
  stats->image.overhead_size = dscene.image_textures.memory_size() +
                               dscene.image_texture_udims.memory_size() +
                               image_cache.memory_size(dscene);

  /* Map image cache stats to eviction statistics. */
  const ImageCacheStats &cache_stats = image_cache.get_stats();
  stats->image.eviction.tiles_loaded = cache_stats.total_loaded;
  stats->image.eviction.tiles_evicted = cache_stats.total_evicted;
  stats->image.eviction.tiles_reloaded = cache_stats.total_reloaded;
  stats->image.eviction.peak_loaded = cache_stats.peak_loaded;
  stats->image.tiled_images_peak_size = size_t(cache_stats.peak_tiled_bytes);
}

void ImageManager::tag_update()
{
  need_update_ = true;
}

bool ImageManager::need_update() const
{
  return need_update_;
}

bool ImageManager::get_use_texture_cache() const
{
  return use_texture_cache;
}

bool ImageManager::get_auto_texture_cache() const
{
  return auto_texture_cache;
}

void ImageManager::report_failures()
{
  /* Report failure once after the full update. If we report an error immediately then
   * exit-on-error will abort the process without waiting for other threads to cleanly finish
   * generating their tx files. */
  const int load_num = load_failure_num.exchange(0);
  if (load_num > 0) {
    LOG_ERROR << "Failed to load " << load_num << " image files";
  }

  const int tx_num = tx_failure_num.exchange(0);
  if (tx_num > 0) {
    LOG_ERROR << "Failed to generate " << tx_num << " tx files";
  }
}

CCL_NAMESPACE_END
