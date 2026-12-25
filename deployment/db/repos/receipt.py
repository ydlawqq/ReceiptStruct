from sqlalchemy.ext.asyncio import AsyncSession
from ..models.models import User, Receipt
from sqlalchemy import func, update, select
from sqlalchemy.dialects.postgresql import insert
import datetime



class ReceiptRepo:
    def __init__(self, session: AsyncSession):
        self.session = session


    async def add_receipt(self, **kwargs):
        stmt = insert(Receipt).values(**kwargs)
        await self.session.execute(stmt)
        await self.session.commit()


    async def get_receipts_by_user_id(self, user_id):
        stmt = (
            select(Receipt)
            .where(Receipt.user_id == user_id)
            .order_by(func.coalesce(Receipt.purchase_date, Receipt.time).desc(), Receipt.id.desc())
        )
        result = await self.session.execute(stmt)
        receipts = result.scalars().all()
        return receipts


    async def get_receipt_by_user_id(self, user_id, receipt_id):
        stmt = select(Receipt).where(Receipt.user_id == user_id, Receipt.id == receipt_id)
        result = await self.session.execute(stmt)
        return result.scalar_one_or_none()

    