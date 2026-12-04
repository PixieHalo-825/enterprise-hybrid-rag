import argparse
import asyncio
from uuid import uuid4

from filelock import FileLock, Timeout

from app.config import get_settings
from app.embedding_manager import create_store, discard_generation, populate_generation
from app.embedding_registry import EmbeddingRegistry
from app.model_services import ModelServices


async def rebuild(settings, registry, profile):
    source = create_store(settings, registry.state.index_generation, require_existing=True)
    generation = uuid4().hex
    target_settings = profile.apply(settings)
    target = create_store(target_settings, generation)
    models = ModelServices(target_settings)
    status = {"completed": 0}
    committed = False
    try:
        await populate_generation(source, target, models, profile, status, from_originals=True)
        registry.activate_profile(profile, generation)
        committed = True
    finally:
        await source.close()
        await models.close()
        if committed:
            await target.close()
        else:
            await discard_generation(target, generation)
    return status["completed"]


def main():
    parser = argparse.ArgumentParser(description="按当前分块配置从原件重建索引，请先关闭知识库服务")
    parser.add_argument("--active-profile", action="store_true", help="沿用已启用的向量模型；默认使用 .env 中的模型")
    args = parser.parse_args()
    settings = get_settings()
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    try:
        with FileLock(settings.data_dir / ".index-owner.lock", timeout=0):
            registry = EmbeddingRegistry(settings)
            profile = registry.get() if args.active_profile else registry.from_settings(settings)
            count = asyncio.run(rebuild(settings, registry, profile))
    except Timeout:
        parser.exit(1, "数据目录正被知识库或其他重建命令使用，请先停止服务。\n")
    except Exception as exc:  # noqa: BLE001
        parser.exit(1, f"索引重建失败：{exc}\n")
    print(f"已按 {profile.model}（{profile.dimensions} 维）重建 {count} 份文档。")


if __name__ == "__main__":
    main()
