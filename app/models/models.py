from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship
from sqlalchemy import Boolean, ForeignKey, Integer, Numeric, String, Text


class Base(DeclarativeBase):
    pass

class User(Base):
    __tablename__ = 'users'

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String)
    email: Mapped[str] = mapped_column(String, unique=True)
    hashed_password: Mapped[str] = mapped_column(String)

    api_keys: Mapped[list['ApiKey']] = relationship('ApiKey', back_populates='user')
    chat_history: Mapped[list['ChatHistory']] = relationship('ChatHistory', back_populates='user')
    credits: Mapped['Credits'] = relationship('Credits', back_populates='user')

    def __repr__(self):
        return f"<User(id={self.id}, name='{self.name}', email='{self.email}')>"
    
class ApiKey(Base):
    __tablename__ = 'api_keys'

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    user_id: Mapped[int] = mapped_column(Integer, ForeignKey('users.id'))
    api_key: Mapped[str] = mapped_column(String, unique=True, index=True)
    enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    deleted: Mapped[bool] = mapped_column(Boolean, default=False)

    user: Mapped['User'] = relationship('User', back_populates='api_keys')
    chat_history: Mapped[list['ChatHistory']] = relationship('ChatHistory', back_populates='api_key')

    def __repr__(self):
        return f"<ApiKey(id={self.id}, user_id={self.user_id}, api_key='{self.api_key}', enabled={self.enabled})>"

class Company(Base):
    __tablename__ = 'companies'

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String)
    website: Mapped[str] = mapped_column(String)

    models: Mapped[list['Model']] = relationship('Model', back_populates='company')

class Model(Base):
    __tablename__ = 'models'

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String)
    company_id: Mapped[int] = mapped_column(Integer, ForeignKey('companies.id'))

    company: Mapped['Company'] = relationship('Company', back_populates='models')
    model_cost: Mapped['ModelCost'] = relationship('ModelCost', back_populates='model', uselist=False)
    chat_history: Mapped[list['ChatHistory']] = relationship('ChatHistory', back_populates='model')

class ModelCost(Base):
    __tablename__ = 'model_costs'

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    model_id: Mapped[int] = mapped_column(Integer, ForeignKey('models.id'))
    input_cost_per1M: Mapped[float] = mapped_column(Numeric(12, 6))
    output_cost_per1M: Mapped[float] = mapped_column(Numeric(12, 6))

    model: Mapped['Model'] = relationship('Model', back_populates='model_cost')

class ChatHistory(Base):
    __tablename__ = 'chat_history'

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    user_id: Mapped[int] = mapped_column(Integer, ForeignKey('users.id'))
    api_id: Mapped[int] = mapped_column(Integer, ForeignKey('api_keys.id'))
    model_id: Mapped[int] = mapped_column(Integer, ForeignKey('models.id'))
    prompt: Mapped[str] = mapped_column(Text)
    response: Mapped[str] = mapped_column(Text)
    input_token: Mapped[int] = mapped_column(Integer)
    output_token: Mapped[int] = mapped_column(Integer)

    timestamp: Mapped[int] = mapped_column(Integer)

    user: Mapped['User'] = relationship('User', back_populates='chat_history')
    api_key: Mapped['ApiKey'] = relationship('ApiKey', back_populates='chat_history')
    model: Mapped['Model'] = relationship('Model', back_populates='chat_history')


    def __repr__(self):
        return f"<ChatHistory(id={self.id}, user_id={self.user_id}, prompt='{self.prompt}', response='{self.response}', input_token={self.input_token}, output_token={self.output_token}, timestamp={self.timestamp})>"

class Credits(Base):
    __tablename__ = 'credits'

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    user_id: Mapped[int] = mapped_column(Integer, ForeignKey('users.id'))
    credits: Mapped[float] = mapped_column(Numeric(12, 4), min=1.0)

    user: Mapped['User'] = relationship('User', back_populates='credits')